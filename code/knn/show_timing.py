import glob
import json

for f in sorted(glob.glob("results/local/timing/*.json")):
    d = json.load(open(f))
    print(f"{f.split('/')[-1]:24s} mrr={d['mrr']:.6f} n_q={d['n_q']:6d} "
          f"build={d['build_s']:7.2f} bb={d['backbone_s']:6.2f} ret={d['retrieve_s']:8.2f} "
          f"cp={d['cp_s']:6.2f} fuse={d['fuse_eval_s']:6.2f} total={d['total_s']:8.2f} "
          f"x={d['ratio_total_over_backbone']:7.2f} gpu={d.get('peak_gpu_MiB')}")
