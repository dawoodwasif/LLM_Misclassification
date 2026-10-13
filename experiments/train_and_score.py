"""Train a FEVER classifier (standard or class-weighted CE) and dump per-instance scores.

Example (GPU, paper scale):
  python experiments/train_and_score.py --model microsoft/deberta-v3-base --refutes_weight 1.0 \
      --n_train 60000 --n_val 2000 --n_test 6000 --epochs 1 --mc_T 20 --out runs/ce_seed7

Weighted CE (diagnostic-guided training-time intervention, RQ4):
  ... --refutes_weight 1.5 --out runs/wce1.5_seed7

Outputs in --out:
  val_logits.pt, test_logits.pt      raw logits + labels (for post-hoc calibration / abstention)
  test_scores.csv                    one row per test instance, every indicator oriented risk-up
  meta.json                          config, accuracy, wall-clock per indicator
"""
import argparse
import json
import os
import sys

import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fever_common import (CLASS_NAMES, REFUTES_ID, Timer, collect_logits, gran,  # noqa: E402
                          load_fever_splits, make_loader, mc_dropout, output_space_scores,
                          tokenize)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--refutes_weight", type=float, default=1.0, help="lambda; 1.0 = standard CE")
    ap.add_argument("--n_train", type=int, default=60000)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=6000)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--eval_bs", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--mc_T", type=int, default=20, help="0 disables MC dropout")
    ap.add_argument("--no_gold", action="store_true", help="skip GraN-Gold")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--freeze_word_emb", action="store_true",
                    help="CPU/low-memory pilot only: freeze the 128k-token word-embedding matrix")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.threads:
        torch.set_num_threads(a.threads)

    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup, set_seed)
    set_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tr, va, te = load_fever_splits(a.n_train, a.n_val, a.n_test, seed=a.data_seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    tr_t, va_t, te_t = (tokenize(d, tok, a.max_len) for d in (tr, va, te))
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3, dtype=torch.float32).to(device)

    if a.freeze_word_emb:
        model.get_input_embeddings().weight.requires_grad_(False)

    # ---------------- training ----------------
    w = torch.ones(3, device=device)
    w[REFUTES_ID] = a.refutes_weight
    loader = make_loader(tr_t, tok, a.bs, shuffle=True)
    steps = int(len(loader) * a.epochs) // a.grad_accum
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    model.train()
    step, micro, log = 0, 0, []
    with Timer() as t_train:
        while step < steps:
            for b in loader:
                b = {k: v.to(device) for k, v in b.items()}
                y = b.pop("labels")
                logits = model(**b).logits
                # weighted mean as in torch: sum_i w_{y_i} l_i / sum_i w_{y_i}
                loss = F.cross_entropy(logits, y, weight=w)
                (loss / a.grad_accum).backward()
                micro += 1
                if micro % a.grad_accum:
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad()
                step += 1
                if step % 50 == 0:
                    log.append((step, float(loss)))
                    print(f"step {step}/{steps} loss {float(loss):.4f}", flush=True)
                if step >= steps:
                    break

    # ---------------- scoring ----------------
    va_l, te_l = make_loader(va_t, tok, a.eval_bs), make_loader(te_t, tok, a.eval_bs)
    timings = {}
    with Timer() as t:
        zv, yv = collect_logits(model, va_l, device)
        zt, yt = collect_logits(model, te_l, device)
    timings["forward_val_test_s"] = t.dt
    torch.save({"logits": zv, "y": yv}, os.path.join(a.out, "val_logits.pt"))
    torch.save({"logits": zt, "y": yt}, os.path.join(a.out, "test_logits.pt"))

    s = output_space_scores(zt)
    df = pd.DataFrame({k: v for k, v in s.items()})
    df["y_true"] = yt.numpy()
    df["true_name"] = [CLASS_NAMES[int(i)] for i in yt]
    df["pred_name"] = [CLASS_NAMES[int(i)] for i in s["pred"]]
    df["correct"] = (s["pred"] == yt.numpy()).astype(int)
    p = F.softmax(zt, -1)
    df["p_gold"] = p[torch.arange(len(yt)), yt].numpy()

    with Timer() as t:
        g, gl = gran(model, te_l, use_gold=False, device=device)
    timings["gran_pred_s"] = t.dt
    df["risk_gran_pred"], df["gran_pred_logit_only"] = g, gl
    if not a.no_gold:
        with Timer() as t:
            g, gl = gran(model, te_l, use_gold=True, device=device)
        timings["gran_gold_s"] = t.dt
        df["risk_gran_gold"], df["gran_gold_logit_only"] = g, gl
    if a.mc_T:
        with Timer() as t:
            v, mi = mc_dropout(model, te_l, T=a.mc_T, device=device)
        timings["mcd_s"] = t.dt
        df["risk_mcd_var"], df["risk_mcd_mi"] = v, mi

    df.to_csv(os.path.join(a.out, "test_scores.csv"), index=False)
    meta = dict(vars(a), device=device, train_steps=steps, train_s=t_train.dt, timings=timings,
                test_acc=float(df["correct"].mean()),
                val_acc=float((zv.argmax(-1) == yv).float().mean()), loss_log=log,
                n_train=len(tr), n_val=len(va), n_test=len(te))
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ("test_acc", "val_acc", "train_s")}))


if __name__ == "__main__":
    main()
