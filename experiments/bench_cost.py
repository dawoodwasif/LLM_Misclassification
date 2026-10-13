"""Per-instance runtime and memory cost of every FEVER indicator (Referee 2: latency/memory axes).

  python experiments/bench_cost.py --model microsoft/deberta-v3-base --n 256 --bs 1 8 --out results/cost

For each indicator we time only the work it needs at deployment, on the same inputs:
  output-space (MSP, MSP+TS, Entropy, Margin, Energy): one forward pass (+ O(C) arithmetic)
  MCD-Var / MCD-MI: T stochastic forward passes
  GraN-Pred / GraN-Gold: one forward + one backward pass to the input embeddings
Peak memory: torch.cuda.max_memory_allocated on GPU; on CPU, each (method, batch size) runs in a
fresh subprocess and we report the increase in peak RSS (ru_maxrss) over the loaded-model baseline. Absolute numbers depend on hardware; the ratios to the
single forward pass are the hardware-portable quantity.
"""
import argparse
import json
import os
import sys
import subprocess
import time

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fever_common import load_fever_splits, make_loader, tokenize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--bs", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--mc_T", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.threads:
        torch.set_num_threads(a.threads)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3, dtype=torch.float32).to(dev).eval()
    _, _, te = load_fever_splits(0, 0, a.n, seed=123)
    te_t = tokenize(te, tok, a.max_len)
    emb = model.get_input_embeddings()

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def fwd(x):
        with torch.no_grad():
            z = model(**x).logits
            p = F.softmax(z, -1)
            _ = (p.max(-1).values, -(p * p.clamp_min(1e-12).log()).sum(-1), torch.logsumexp(z, -1))

    def mcd(x):
        model.train()
        with torch.no_grad():
            for _ in range(a.mc_T):
                F.softmax(model(**x).logits, -1)
        model.eval()

    def gran_pred(x):
        x = dict(x)
        ids = x.pop("input_ids")
        e = emb(ids).detach().requires_grad_(True)
        z = model(inputs_embeds=e, **x).logits
        loss = F.cross_entropy(z, z.argmax(-1), reduction="sum")
        torch.autograd.grad(loss, e)[0].norm(dim=-1).mean(-1)

    methods = {"forward (MSP, MSP+TS, Entropy, Margin, Energy)": fwd,
               f"MCD-Var / MCD-MI (T={a.mc_T})": mcd,
               "GraN-Pred / GraN-Gold (fwd+bwd)": gran_pred}
    if a.one is not None:  # worker: one (method, batch size) in a fresh process
        mi, bs = (int(x) for x in a.one.split(","))
        name, fn = list(methods.items())[mi]
        loader = make_loader(te_t, tok, bs)
        batches = [{k: v.to(dev) for k, v in b.items() if k != "labels"} for b in loader]
        def hwm():  # peak RSS (VmHWM) in MB
            return int([l for l in open("/proc/self/status") if l.startswith("VmHWM")][0].split()[1]) / 1024
        try:  # reset the peak-RSS watermark so data loading does not mask inference memory
            open("/proc/self/clear_refs", "w").write("5")
        except OSError:
            pass
        base_rss = int([l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]) / 1024
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
            base_gpu = torch.cuda.memory_allocated() / 2**20
        fn(batches[0]); sync()  # warm-up
        t0 = time.perf_counter()
        for b in batches:
            fn(b)
        sync()
        dt = time.perf_counter() - t0
        mem = (torch.cuda.max_memory_allocated() / 2**20 - base_gpu) if dev == "cuda" else \
            hwm() - base_rss
        print("RESULT" + json.dumps(dict(device=dev, threads=torch.get_num_threads(), batch_size=bs,
                                         method=name, ms_per_instance=1000 * dt / a.n,
                                         peak_extra_mem_MB=mem)), flush=True)
        return
    res = []
    for bs in a.bs:
        for mi in range(len(methods)):
            cmd = [sys.executable, "-I", os.path.abspath(__file__), "--model", a.model, "--n", str(a.n),
                   "--mc_T", str(a.mc_T), "--max_len", str(a.max_len), "--threads", str(a.threads),
                   "--out", a.out, "--one", f"{mi},{bs}"]
            out = subprocess.run(cmd, capture_output=True, text=True).stdout
            r = json.loads([l for l in out.splitlines() if l.startswith("RESULT")][0][6:])
            res.append(r)
            print(r, flush=True)
    for bs in a.bs:
        base = [r for r in res if r["batch_size"] == bs and r["method"].startswith("forward")][0]
        for r in res:
            if r["batch_size"] == bs:
                r["latency_x_forward"] = r["ms_per_instance"] / base["ms_per_instance"]
    json.dump(res, open(os.path.join(a.out, "cost.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
