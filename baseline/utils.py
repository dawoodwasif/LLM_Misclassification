import torch
import numpy as np

# nli_fever mapping (also covers common alt strings)
LABEL_MAP = {
    "SUPPORTS": 0,
    "NOT ENOUGH INFO": 1,
    "REFUTES": 2,
    "entailment": 0,
    "neutral": 1,
    "contradiction": 2,
}

def pick_eval_split(ds_dict):
    for k in ["validation", "val", "dev", "labelled_dev", "valid", "test"]:
        if k in ds_dict:
            return k
    for k in ds_dict.keys():
        if k != "train":
            return k
    raise ValueError(f"No eval split found. Available: {list(ds_dict.keys())}")

def label_to_id(x):
    # Handles int labels (ClassLabel) and string labels.
    if x is None:
        return -1
    if isinstance(x, (int, np.integer)):
        return int(x) if int(x) in (0, 1, 2) else -1
    if isinstance(x, str):
        x2 = x.strip()
        return LABEL_MAP.get(x2, LABEL_MAP.get(x2.lower(), -1))
    return -1

class TemperatureScaler(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.log_T = torch.nn.Parameter(torch.zeros(()))  # T = exp(log_T)

    def forward(self, logits):
        T = torch.exp(self.log_T).clamp(1e-3, 1e3)
        return logits / T
