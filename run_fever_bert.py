# run_fever_bert.py
# Works with modern `datasets` versions by using the parquet-based FEVER variant:
#   dataset: pietrolesci/nli_fever  (FEVER reformatted as NLI: evidence-text + claim -> 3-way label)
#
# Quick run (Windows PowerShell):
#   python run_fever_bert.py --out_dir runs\fever_bert --epochs 1 --max_train 60000 --max_eval 6000 --mc_T 20 --gradN 2000
#
# Notes:
# - nli_fever community reports the "premise" and "hypothesis" column NAMES are swapped.
#   By default, this script uses --swap_pair=1 to correct that.
# - Labels follow nli_fever mapping:
#     SUPPORTS/entailment -> 0
#     NOT ENOUGH INFO/neutral -> 1
#     REFUTES/contradiction -> 2

import argparse
import os
import math
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.nn import functional as F

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed,
)

# Local imports
from utils import pick_eval_split, label_to_id
from data import infer_text_columns, preprocess, extract_display_text
from scoring import compute_basic_scores, fit_temperature, mc_dropout_scores, grad_norm_indicator

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_name", type=str, default="pietrolesci/nli_fever")
    ap.add_argument("--dataset_config", type=str, default=None)  # usually None for nli_fever
    ap.add_argument("--model_name", type=str, default="bert-base-uncased")
    ap.add_argument("--out_dir", type=str, default=r"runs\fever_bert")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max_len", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--train_bs", type=int, default=16)
    ap.add_argument("--eval_bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_train", type=int, default=60000)
    ap.add_argument("--max_eval", type=int, default=6000)
    ap.add_argument("--mc_T", type=int, default=20)
    ap.add_argument("--gradN", type=int, default=2000)
    ap.add_argument("--use_pair", type=int, default=1)              # 1 = premise+hypothesis, 0 = single sequence
    ap.add_argument("--swap_pair", type=int, default=1)             # 1 = fix swapped column naming in nli_fever
    ap.add_argument("--claim_only_from_pair", type=str, default="premise", choices=["premise", "hypothesis"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load dataset (parquet-based, no dataset-script loading)
    if args.dataset_config:
        ds = load_dataset(args.dataset_name, args.dataset_config)
    else:
        ds = load_dataset(args.dataset_name)

    valid_keys = [k for k in ds.keys()] # dummy check
    
    eval_split = pick_eval_split(ds)

    # Keep only labeled rows
    def is_labeled(ex):
        y = ex.get("label", ex.get("gold_label", None))
        return label_to_id(y) != -1

    train = ds["train"].filter(is_labeled)
    eval_ds = ds[eval_split].filter(is_labeled)

    # Quickstart caps
    if args.max_train > 0:
        train = train.select(range(min(args.max_train, len(train))))
    if args.max_eval > 0:
        eval_ds = eval_ds.select(range(min(args.max_eval, len(eval_ds))))

    has_pair_train, has_claim_train = infer_text_columns(train)
    has_pair_eval, has_claim_eval = infer_text_columns(eval_ds)

    # If user asked for pair but dataset doesn't have it, auto-fallback
    use_pair = bool(args.use_pair) and has_pair_train and has_pair_eval

    # Build a text list aligned with eval_ds for the CSV output
    display_texts = [
        extract_display_text(ex, bool(args.swap_pair), args.claim_only_from_pair) 
        for ex in eval_ds
    ]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    train_tok = train.map(
        lambda x: preprocess(
            x, tokenizer, args.max_len, use_pair=use_pair,
            swap_pair=bool(args.swap_pair),
            claim_only_from_pair=args.claim_only_from_pair,
        ),
        batched=True,
        remove_columns=train.column_names,
    )
    eval_tok = eval_ds.map(
        lambda x: preprocess(
            x, tokenizer, args.max_len, use_pair=use_pair,
            swap_pair=bool(args.swap_pair),
            claim_only_from_pair=args.claim_only_from_pair,
        ),
        batched=True,
        remove_columns=eval_ds.column_names,
    )

    # Final safety: drop any -1 labels (should be none after filtering)
    train_tok = train_tok.filter(lambda x: x["labels"] != -1)
    eval_tok = eval_tok.filter(lambda x: x["labels"] != -1)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=3).to(device)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = (preds == labels).mean()
        return {"accuracy": float(acc)}

    targs = TrainingArguments(
        output_dir=args.out_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_bs,
        per_device_eval_batch_size=args.eval_bs,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_steps=50,
        report_to=[],
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        processing_class=tokenizer,   # newer transformers prefers processing_class over tokenizer
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)

    # Collect logits on eval set
    model.eval()
    eval_loader = torch.utils.data.DataLoader(
        eval_tok, batch_size=args.eval_bs, shuffle=False, collate_fn=collator
    )

    all_logits = []
    all_y = []

    for batch in tqdm(eval_loader, desc="Eval logits"):
        y = batch["labels"].to(device)
        inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        out = model(**inp)
        all_logits.append(out.logits.detach().cpu())
        all_y.append(y.detach().cpu())

    logits = torch.cat(all_logits, dim=0)
    y_true = torch.cat(all_y, dim=0)

    # Use scoring module
    probs, pred, msp, ent, margin, energy = compute_basic_scores(logits)

    # Temperature scaling on a calibration subset of eval
    cal_n = min(2000, logits.size(0))
    scaler, Ttemp = fit_temperature(logits[:cal_n], y_true[:cal_n], device=device)
    with torch.no_grad():
        logits_scaled = (logits.to(device) / torch.exp(scaler.log_T).to(device)).cpu()
        probs_s = F.softmax(logits_scaled, dim=-1)
        msp_temp = probs_s.max(dim=-1).values

    # MC Dropout and grad-norm indicators
    mc_var = torch.zeros(logits.size(0))
    mc_mi = torch.zeros(logits.size(0))
    grad_norm = torch.full((logits.size(0),), float("nan"))

    offset = 0
    for batch in tqdm(eval_loader, desc="MC Dropout + GradNorm"):
        bsz = batch["labels"].size(0)
        y = batch["labels"].to(device)

        inp = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        v, mi = mc_dropout_scores(model, inp, T=args.mc_T)
        mc_var[offset:offset + bsz] = v.detach().cpu()
        mc_mi[offset:offset + bsz] = mi.detach().cpu()

        if offset < args.gradN:
            take = min(bsz, args.gradN - offset)
            input_ids = batch["input_ids"][:take].to(device)
            attn = batch["attention_mask"][:take].to(device)
            labels = batch["labels"][:take].to(device)
            ttids = batch.get("token_type_ids", None)
            if ttids is not None:
                ttids = ttids[:take].to(device)

            gn = grad_norm_indicator(model, input_ids, attn, labels, token_type_ids=ttids)
            grad_norm[offset:offset + take] = gn.detach().cpu()

        offset += bsz

    correct = (pred.cpu() == y_true).int()
    
    # Keep display_texts aligned; if token filtering reduced rows, truncate safely.
    n_out = int(logits.size(0))
    display_texts = display_texts[:n_out] + [""] * max(0, n_out - len(display_texts))

    df = pd.DataFrame({
        "idx": np.arange(n_out),
        "text": display_texts,
        "y_true": y_true.numpy(),
        "y_pred": pred.cpu().numpy(),
        "correct": correct.numpy(),

        # 8 indicators (plus temp itself)
        "msp": msp.cpu().numpy(),
        "entropy": ent.cpu().numpy(),
        "margin": margin.cpu().numpy(),
        "energy": energy.cpu().numpy(),
        "temp": np.full((n_out,), Ttemp),
        "msp_temp": msp_temp.cpu().numpy(),
        "mc_var_maxprob": mc_var.numpy(),
        "mc_mutual_info": mc_mi.numpy(),
        "grad_norm": grad_norm.numpy(),
    })

    out_csv = os.path.join(args.out_dir, "fever_eval_scores.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")
    print("Done.")

if __name__ == "__main__":
    main()
