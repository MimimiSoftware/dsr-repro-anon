"""Part 2 of the TNTComplEx patch: dispatch sites and imports."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return p.read_text(encoding="utf-8")


def write(p, text):
    p.write_text(text, encoding="utf-8", newline="\n")


def sub_once(rel, old, new):
    p = ROOT / rel
    t = read(p)
    n = t.count(old)
    if n != 1:
        raise SystemExit(f"[abort] {rel}: pattern occurs {n} times\n{old!r}")
    write(p, t.replace(old, new))


TERN = ('    model = (TeRDy(sizes, args.rank, alpha=10.0) if args.backbone == "TeRDy"\n'
        '             else TCompoundE(sizes, args.rank))')
TERN_NOA = ('    model = (TeRDy(sizes, args.rank) if args.backbone == "TeRDy"\n'
            '             else TCompoundE(sizes, args.rank))')
NEW_MODEL = '    model = build_backbone(args.backbone, sizes, args.rank)'

for rel, old in (("code/knn/bucket_ranks.py", TERN),
                 ("code/knn/cp_only.py", TERN),
                 ("code/knn/dr_only.py", TERN),
                 ("code/knn/clean_eval.py", TERN_NOA),
                 ("code/knn/diag_filter_leak.py", TERN_NOA)):
    sub_once(rel, old, NEW_MODEL)

sub_once("code/knn/cache_scores.py",
         '    if args.backbone == "TeRDy":\n'
         '        model = TeRDy((n_ent, n_pred, n_ent, n_ts), args.rank, alpha=args.alpha)\n'
         '    else:\n'
         '        model = TCompoundE((n_ent, n_pred, n_ent, n_ts), args.rank)',
         '    model = build_backbone(args.backbone, (n_ent, n_pred, n_ent, n_ts), args.rank)')

sub_once("code/knn/cp_dr_lean.py",
         '    if args.backbone == "TeRDy":\n'
         '        model = TeRDy(sizes, args.rank, alpha=args.alpha)\n'
         '    else:\n'
         '        model = TCompoundE(sizes, args.rank)',
         '    model = build_backbone(args.backbone, sizes, args.rank)')

# cfg["model"] dispatch: send unknown architectures (i.e. TNTComplEx) to the factory
RAISE8 = '        raise SystemExit(f"unknown model {_arch!r} in {args.run}/config.json")'
NEW8 = '        model = build_backbone(_arch, tuple(cfg["sizes"]), cfg["hp"]["rank"])'
for rel in ("code/knn/dense_knn_gpu.py", "code/knn/eval_backbone_test.py",
            "code/knn/dense_knn_stream.py"):
    sub_once(rel, RAISE8, NEW8)

sub_once("code/knn/dense_knn_retune.py",
         '    raise SystemExit(f"unknown model {_arch!r} in {args.run}/config.json")',
         '    model = build_backbone(_arch, tuple(cfg["sizes"]), cfg["hp"]["rank"])')

IMPORTS = [
    ("code/knn/bucket_ranks.py", "from models import TeRDy, TCompoundE"),
    ("code/knn/cp_only.py", "from models import TeRDy, TCompoundE"),
    ("code/knn/dr_only.py", "from models import TeRDy, TCompoundE"),
    ("code/knn/clean_eval.py", "from models import TCompoundE, TeRDy"),
    ("code/knn/diag_filter_leak.py", "from models import TCompoundE, TeRDy"),
    ("code/knn/dense_knn_gpu.py", "from models import TCompoundE, TeRDy"),
    ("code/knn/eval_backbone_test.py", "from models import TeRDy, TCompoundE"),
    ("code/knn/dense_knn_stream.py", "from models import TCompoundE, TeRDy"),
    ("code/knn/dense_knn_retune.py", "from models import TCompoundE, TeRDy"),
]
for rel, old in IMPORTS:
    p = ROOT / rel
    t = read(p)
    if "build_backbone" in t:
        continue
    if t.count(old) != 1:
        raise SystemExit(f"[abort] {rel}: import line occurs {t.count(old)} times")
    write(p, t.replace(old, old + ", build_backbone"))

# eval_test.py has its own build_model helper
sub_once("code/backbone/eval_test.py",
         '    if name == "TeRDy":\n'
         '        return TeRDy(sizes, rank, alpha=10)\n'
         '    return TCompoundE(sizes, rank)',
         '    return build_backbone(name, sizes, rank)')
sub_once("code/backbone/eval_test.py",
         "from models import TeRDy, TCompoundE",
         "from models import TeRDy, TCompoundE, build_backbone")

# generic ckpt loader used by clean_eval / dense_knn_* wrappers
sub_once("code/knn/tkg_knn.py",
         'model = TeRDy(size, rank, alpha=10) if cfg.get("model", "TeRDy") == "TeRDy" else TCompoundE(size, rank)',
         'model = build_backbone(cfg.get("model", "TeRDy"), size, rank)')
sub_once("code/knn/tkg_knn.py",
         "from models import TeRDy, TCompoundE  # noqa: F401",
         "from models import TeRDy, TCompoundE, build_backbone  # noqa: F401")

print("patched part 2")
