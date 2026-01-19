import torch
from torch.nn import functional as F
from utils import TemperatureScaler

@torch.no_grad()
def compute_basic_scores(logits):
    probs = F.softmax(logits, dim=-1)
    msp = probs.max(dim=-1).values
    ent = -(probs * (probs.clamp_min(1e-12).log())).sum(dim=-1)
    top2 = torch.topk(probs, k=2, dim=-1).values
    margin = top2[:, 0] - top2[:, 1]
    energy = -torch.logsumexp(logits, dim=-1)
    pred = probs.argmax(dim=-1)
    return probs, pred, msp, ent, margin, energy

def fit_temperature(logits_cal, y_cal, device):
    scaler = TemperatureScaler().to(device)
    opt = torch.optim.LBFGS(scaler.parameters(), lr=0.5, max_iter=50)

    y_cal = y_cal.to(device)
    logits_cal = logits_cal.to(device)

    def closure():
        opt.zero_grad(set_to_none=True)
        scaled = scaler(logits_cal)
        loss = F.cross_entropy(scaled, y_cal)
        loss.backward()
        return loss

    opt.step(closure)
    T = float(torch.exp(scaler.log_T).detach().cpu())
    return scaler, T

@torch.no_grad()
def mc_dropout_scores(model, batch, T=20):
    model.train()
    probs_list = []
    for _ in range(T):
        out = model(**batch)
        probs = F.softmax(out.logits, dim=-1)
        probs_list.append(probs.unsqueeze(0))
    P = torch.cat(probs_list, dim=0)  # [T, B, C]
    p_mean = P.mean(dim=0)            # [B, C]

    maxprob_var = P.max(dim=-1).values.var(dim=0)  # [B]

    H_mean = -(p_mean * (p_mean.clamp_min(1e-12).log())).sum(dim=-1)  # [B]
    H_each = -(P * (P.clamp_min(1e-12).log())).sum(dim=-1)            # [T, B]
    MI = H_mean - H_each.mean(dim=0)                                   # [B]

    model.eval()
    return maxprob_var, MI

def grad_norm_indicator(model, input_ids, attention_mask, labels, token_type_ids=None):
    model.train()
    emb_layer = model.get_input_embeddings()
    inputs_embeds = emb_layer(input_ids)
    inputs_embeds = inputs_embeds.detach().requires_grad_(True)

    kwargs = dict(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)
    if token_type_ids is not None:
        kwargs["token_type_ids"] = token_type_ids

    out = model(**kwargs)
    loss = out.loss

    grads = torch.autograd.grad(loss, inputs_embeds, retain_graph=False, create_graph=False)[0]
    token_norm = torch.norm(grads, dim=-1)  # [B, L]
    mask = attention_mask.float()
    denom = mask.sum(dim=-1).clamp_min(1.0)
    per_ex = (token_norm * mask).sum(dim=-1) / denom  # [B]

    model.eval()
    return per_ex.detach()
