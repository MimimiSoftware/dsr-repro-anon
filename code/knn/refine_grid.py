"""Print two comma-separated coefficient grids that bracket the coarse pick.

Usage: python code/knn/refine_grid.py results/local/gfull_s0_valid_coarse.json
Output: g1-grid g2-grid  (single line, space separated, so bash `read A B` works)

The coarse pass is 5x5; this emits a 4x4 neighbourhood around its argmax so the
two stages together cover the same region the flat 9-value grid would, while
needing far fewer full-TEST evaluations.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _fmt(v: float) -> str:
    if v == int(v):
        return str(int(v))
    return f"{v:g}"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    both = d["picks"]["both"]
    g1, g2 = float(both["g1"]), float(both["g2"])

    def band(g: float, anchors: list[float]) -> str:
        cand = {0.0, g}
        if g > 0:
            cand |= {g * 0.5, g * 2.0}
        # keep the anchors that sit adjacent to g so the fine grid can move
        for a in anchors:
            if g > 0 and 0.4 * g <= a <= 2.5 * g:
                cand.add(a)
        return ",".join(_fmt(x) for x in sorted(cand))

    print(band(g1, [0.5, 1, 2, 5, 12, 20, 40, 80]),
          band(g2, [1, 3, 8, 20, 40, 80, 160, 320]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
