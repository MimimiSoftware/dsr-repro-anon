"""Pick (gamma, k:tau) by VALID-1 gain and print 'GAMMA K:TAU'.

Two json flavours exist in this repo:
  * residual_form.py grid  -> each grid cell already carries dV1/dV2/dAll
  * score_from_nb.py grid  -> carries base_v1/base_v2 at the config level
Handle both, so the same helper works for the TCE chain and the kNN retune.
"""
import json
import sys

d = json.load(open(sys.argv[1]))
best, bg, bk = -9.0, None, None
for c in d["configs"]:
    for g in c["grid"]:
        if "dV1" in g:
            gain = g["dV1"]
        else:
            base_v1 = c.get("base_v1")
            if base_v1 is None:
                continue
            gain = g["v1"] - base_v1
        if gain > best:
            best, bg, bk = gain, g["gamma"], (c["k"], c["tau"])
if bg is None:
    sys.exit("no config produced a VALID-1 gain")
print(f"{bg} {bk[0]}:{bk[1]}")
