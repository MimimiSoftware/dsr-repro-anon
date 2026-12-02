"""Pack the files changed for the TNTComplEx backbone into one tarball."""
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist/tnt_patch.tar.gz"

FILES = [
    "code/backbone/models.py",
    "code/backbone/regularizers.py",
    "code/backbone/train_clean.py",
    "code/backbone/eval_test.py",
    "code/knn/clean_eval.py",
    "code/knn/bucket_ranks.py",
    "code/knn/cp_only.py",
    "code/knn/dr_only.py",
    "code/knn/cache_scores.py",
    "code/knn/cp_dr_lean.py",
    "code/knn/dense_knn_gpu.py",
    "code/knn/dense_knn_stream.py",
    "code/knn/dense_knn_retune.py",
    "code/knn/eval_backbone_test.py",
    "code/knn/diag_filter_leak.py",
    "code/knn/tkg_knn.py",
    "scripts/_check_tnt.py",
    "scripts/_tnt_hp.sh",
    "scripts/_remote_five_arms.sh",
    "scripts/_six_rows.py",
]

OUT.parent.mkdir(parents=True, exist_ok=True)
with tarfile.open(OUT, "w:gz") as tf:
    for rel in FILES:
        p = ROOT / rel
        if not p.exists():
            raise SystemExit(f"missing {rel}")
        tf.add(p, arcname=rel)
print(f"wrote {OUT} ({OUT.stat().st_size:,} B, {len(FILES)} files)")
