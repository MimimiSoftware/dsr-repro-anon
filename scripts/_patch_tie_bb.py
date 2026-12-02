"""Route tie_rules.py / form_compare_main.py through build_backbone so a TCompoundE
checkpoint is not instantiated as a TeRDy module."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TERN = re.compile(
    r"model = \(TeRDy\(sizes, args\.rank, alpha=10\.0\) if args\.backbone == \"TeRDy\"\s*\n\s*else TCompoundE\(sizes, args\.rank\)\)",
    re.M,
)
TERN2 = re.compile(
    r"model = \(TeRDy\(sizes, args\.rank\) if args\.backbone == \"TeRDy\"\s*\n\s*else TCompoundE\(sizes, args\.rank\)\)",
    re.M,
)

for rel in ["scripts/tie_rules.py", "scripts/form_compare_main.py"]:
    p = ROOT / rel
    text = p.read_text(encoding="utf-8")
    before = text
    text = TERN.sub("model = build_backbone(args.backbone, sizes, args.rank)", text)
    text = TERN2.sub("model = build_backbone(args.backbone, sizes, args.rank)", text)
    if text == before:
        print(f"[none] {rel} (pattern not found)")
        continue
    text = text.replace(
        'choices=["TeRDy", "TCompoundE"]',
        'choices=["TeRDy", "TCompoundE", "TNTComplEx"]',
    )
    if "from models import TCompoundE, TeRDy" in text and "build_backbone" not in text.split("\n")[105 if False else 0]:
        text = text.replace(
            "from models import TCompoundE, TeRDy",
            "from models import TCompoundE, TeRDy, build_backbone",
        )
    p.write_text(text, encoding="utf-8")
    print(f"[ok] {rel}")
