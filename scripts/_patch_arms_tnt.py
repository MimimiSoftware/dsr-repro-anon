"""Add TNTComplEx variants to the five-arm script and make the backbone name explicit."""
import re
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "scripts/_remote_five_arms.sh"
t = p.read_text(encoding="utf-8")

TCE = ["ICEWS14", "ICEWS05-15", "GDELT_DCLEAN", "GDELT_PUB",
       "ICEWS14_R4000", "ICEWS05-15_R4000"]
TNT = {
    "TNT_ICEWS14":      ("data/ICEWS14",      "tntcomplex_ICEWS14",      6000, "$CONFIGS_ICEWS"),
    "TNT_ICEWS05-15":   ("data/ICEWS05-15",   "tntcomplex_ICEWS05-15",   8000, "$CONFIGS_ICEWS"),
    "TNT_GDELT_PUB":    ("data/GDELT_public", "tntcomplex_GDELTpub",     6000, "$CONFIGS_GDELT"),
    "TNT_GDELT_DCLEAN": ("data/GDELT",        "tntcomplex_GDELTdclean",  6000, "$CONFIGS_GDELT"),
}


def add_bb(name: str, bb: str) -> None:
    global t
    pat = re.compile(r"^(\s*" + re.escape(name) + r"\)[^\n]*?)\s*;;\s*$", re.M)
    m = pat.search(t)
    assert m, f"row not found: {name}"
    line = m.group(1)
    if "BB=" in line:
        return
    t = t[:m.start()] + line + f" BB={bb} ;;" + t[m.end():]


for n in TCE:
    add_bb(n, "TCompoundE")

anchor = next(m for m in re.finditer(r"^\s*ICEWS05-15_R4000\).*$", t, re.M))
block = "".join(
    f"\n    {k}) D={d}; STEM={s}; R={r}; QS=1; CFG={c}; BB=TNTComplEx ;;"
    for k, (d, s, r, c) in TNT.items()
)
t = t[:anchor.end()] + block + t[anchor.end():]

t = t.replace("--backbone TCompoundE", '--backbone "$BB"')
assert "--backbone TCompoundE" not in t
p.write_text(t, encoding="utf-8", newline="\n")
print("patched five-arms for TNTComplEx")
