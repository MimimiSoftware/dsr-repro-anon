"""Chunked probe: does dr_evidence reproduce the table-3 pure / DR-only numbers?"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "code/knn")
import tkg_knn as T
from cp_dr_lean import dr_evidence, log_softmax

data = Path("data/ICEWS14")
run = Path("runs/TeRDy_ICEWS14_seed0")
cfg = json.loads((run / "config.json").read_text())
cfg["runtime"] = "code/backbone"
train = T.read_split(data, "train")
facts = T.read_split(data, "test")
n_ent, n_rel, _ = T.infer_sizes(train)
q = T.make_queries(facts, n_rel)
flt = pickle.loads((data / "to_skip.pickle").read_bytes())
dev = torch.device("cuda:0")
model = T.load_backbone(cfg, run, dev)


def mrr(s):
    return round(float((1 / T.filtered_ranks(s, q, flt, n_rel)).mean()), 6)


tr = T.make_queries(train, n_rel)
K, V = [], tr[:, 2].astype(np.int64)
with torch.no_grad():
    for c0 in range(0, len(tr), 8192):
        blk = tr[c0:c0 + 8192]
        K.append(model.get_queries(torch.as_tensor(blk, device=dev))[:, :model.rank].float().cpu().numpy())
K = np.concatenate(K)
K /= np.maximum(np.linalg.norm(K, axis=1, keepdims=True), 1e-8)

k, tau = 512, 0.05
logp = np.zeros((len(q), n_ent), np.float64)
mass = np.zeros(len(q))
for c0 in range(0, len(q), 512):
    c1 = min(c0 + 512, len(q))
    with torch.no_grad():
        qv = model.get_queries(torch.as_tensor(q[c0:c1], device=dev))[:, :model.rank].float().cpu().numpy()
    qv /= np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-8)
    sim = qv @ K.T
    top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    s = np.take_along_axis(sim, top, axis=1)
    order = np.argsort(-s, axis=1)
    top = np.take_along_axis(top, order, axis=1)
    s = np.take_along_axis(s, order, axis=1)
    logp[c0:c1] = dr_evidence(s, V[top], n_ent, k, tau)
    mass[c0:c1] = np.exp(logp[c0:c1]).sum(axis=1)

print("rows with mass", int((mass > 1.5).sum()), "/", len(q), "mean mass", round(float(mass.mean()), 3))
print("pure (dr_evidence)", mrr(logp))

base = T.backbone_scores(model, q, n_ent, 1024, dev)
b = log_softmax(base)
print("base", mrr(base))
for g2 in (0.1, 0.2, 0.3):
    print(f"DR-only g2={g2}", mrr(b + g2 * logp))
