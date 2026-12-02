"""Add the TNTComplEx third backbone and centralise backbone construction.

Every edit below is asserted to apply exactly once; the script is idempotent
in the sense that a second run fails loudly instead of patching twice.
"""
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return p.read_text(encoding="utf-8")


def write(p, text):
    p.write_text(text, encoding="utf-8", newline="\n")


def sub_once(text, old, new, where):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"[abort] {where}: pattern occurs {n} times")
    return text.replace(old, new)


MODELS = '''
class TNTComplEx(TKBCModel):
    """TNTComplEx (Lacroix, Obozinski, Usunier, ICLR 2020; arXiv:2004.04926).

        x_hat_ijkl = Re( < u_i , v^t_j * t_l + v_j , conj(u_k) > )

    One entity table shared by subject and object, a time-varying relation
    table, a time-invariant relation table and a timestamp table.  Relation
    ids already include the reciprocal relations, so |P| counts both.

    The ranked form needed by the retrieval module is the same bilinear
    factorisation as the other backbones:  get_queries gives q = u_i * b and
    get_rhs gives the (2d) entity rows, so  score = q @ W  and no part of the
    downstream code needs to know about the complex algebra.
    """

    def __init__(self, sizes: Tuple[int, int, int, int], rank: int,
                 init_size: float = 1e-2):
        super(TNTComplEx, self).__init__()
        self.sizes = sizes
        self.rank = rank
        self.embeddings = nn.ModuleList([
            nn.Embedding(sizes[0], 2 * rank),   # entities (subject == object)
            nn.Embedding(sizes[1], 2 * rank),   # v^t : time-varying relation
            nn.Embedding(sizes[1], 2 * rank),   # v   : time-invariant relation
            nn.Embedding(sizes[3], 2 * rank),   # timestamps
        ])
        for emb in self.embeddings:
            emb.weight.data *= init_size

    @staticmethod
    def has_time():
        return True

    # real part in [:, :rank], imaginary part in [:, rank:]
    def _split(self, x):
        return x[:, :self.rank], x[:, self.rank:]

    def _relation_part(self, rel_t, rel, time):
        """b = v^t * t + v  (complex product + complex sum)."""
        tr, ti = self._split(rel_t)
        rr, ri = self._split(rel)
        wr, wi = self._split(time)
        return tr * wr - ti * wi + rr, tr * wi + ti * wr + ri

    def score(self, x):
        lhs = self.embeddings[0](x[:, 0])
        rel_t = self.embeddings[1](x[:, 1])
        rel = self.embeddings[2](x[:, 1])
        rhs = self.embeddings[0](x[:, 2])
        time = self.embeddings[3](x[:, 3])
        ar, ai = self._split(lhs)
        orr, oi = self._split(rhs)
        br, bi = self._relation_part(rel_t, rel, time)
        # Re(a * b * conj(o))
        return (ar * br * orr + ar * bi * oi + ai * br * oi
                - ai * bi * orr).sum(1, keepdim=True)

    def forward(self, x):
        lhs = self.embeddings[0](x[:, 0])
        rel_t = self.embeddings[1](x[:, 1])
        rel = self.embeddings[2](x[:, 1])
        rhs = self.embeddings[0](x[:, 2])
        time = self.embeddings[3](x[:, 3])

        ar, ai = self._split(lhs)
        orr, oi = self._split(rhs)
        br, bi = self._relation_part(rel_t, rel, time)

        # q = u_i * b, then score = Re(q @ conj(W))
        left = torch.cat([ar * br - ai * bi, ar * bi + ai * br], dim=1)
        right = self.embeddings[0].weight

        def mod(u, v):
            return torch.sqrt(u * u + v * v + 1e-12)

        factors = (mod(ar, ai), mod(orr, oi), mod(br, bi), mod(*self._split(rel)))
        return left @ right.t(), factors, self.embeddings[3].weight

    def get_rhs(self, chunk_begin: int, chunk_size: int):
        return self.embeddings[0].weight.data[
            chunk_begin:chunk_begin + chunk_size].transpose(0, 1)

    def get_queries(self, queries: torch.Tensor):
        lhs = self.embeddings[0](queries[:, 0])
        rel_t = self.embeddings[1](queries[:, 1])
        rel = self.embeddings[2](queries[:, 1])
        time = self.embeddings[3](queries[:, 3])
        ar, ai = self._split(lhs)
        br, bi = self._relation_part(rel_t, rel, time)
        return torch.cat([ar * br - ai * bi, ar * bi + ai * br], dim=1)


def build_backbone(name: str, sizes, rank: int, alpha: float = 10.0):
    """Single place that knows which embedding class a run uses."""
    if name == "TNTComplEx":
        return TNTComplEx(sizes, rank)
    if name == "TeRDy":
        return TeRDy(sizes, rank, alpha=alpha)
    if name == "TCompoundE":
        return TCompoundE(sizes, rank)
    raise SystemExit(f"unknown backbone {name!r}")
'''

OMEGA = '''
class OmegaTNT(Regularizer):
    """TNTComplEx embedding regulariser (paper Eq. 8).

        Omega^3 = 1/3 ( 2||u_i||^3 + 2||u_k||^3 + ||v^t_j * t_l||^3 + ||v_j||^3 )

    The four factors arrive as moduli of the complex vectors; the 1/3 and the
    per-term coefficients (2,2,1,1) are applied here.  Averaged over the batch
    exactly like N3 so the weight scale carries over from the other backbones.
    """

    def __init__(self, weight: float, coeffs=(2.0, 2.0, 1.0, 1.0)):
        super(OmegaTNT, self).__init__()
        self.weight = weight
        self.coeffs = coeffs

    def forward(self, factors):
        norm = 0
        for c, f in zip(self.coeffs, factors):
            norm = norm + c * torch.sum(torch.abs(f) ** 3)
        return self.weight * norm / (3.0 * factors[0].shape[0])
'''


def patch_models():
    p = ROOT / "code/backbone/models.py"
    t = read(p)
    if "class TNTComplEx" in t:
        raise SystemExit("[abort] models.py already has TNTComplEx")
    write(p, t.rstrip("\n") + "\n" + MODELS)


def patch_regularizers():
    p = ROOT / "code/backbone/regularizers.py"
    t = read(p)
    if "class OmegaTNT" in t:
        raise SystemExit("[abort] regularizers.py already has OmegaTNT")
    write(p, t.rstrip("\n") + "\n" + OMEGA)


def patch_train():
    p = ROOT / "code/backbone/train_clean.py"
    t = read(p)
    t = sub_once(t, "from models import TeRDy,TCompoundE",
                 "from models import TeRDy,TCompoundE,build_backbone", "train imports")
    t = sub_once(t, "from regularizers import N3,Lambda3",
                 "from regularizers import N3,Lambda3,OmegaTNT", "reg imports")
    t = sub_once(t, "PAPER_TCE={'ICEWS14'", "TNT_HP={'ICEWS14':dict(rank=6000,lr=.1,batch=4000,emb=.01,time=.01,freq=0.),\n"
                 "        'ICEWS05-15':dict(rank=8000,lr=.08,batch=6000,emb=.002,time=.1,freq=0.),\n"
                 "        'GDELT':dict(rank=6000,lr=.35,batch=2000,emb=.001,time=.001,freq=0.)}\n"
                 "# phase F of docs/TNTComplEx第三骨干_实验计划_20261126.md: the authors'\n"
                 "# small configuration, used only to check that the implementation reproduces\n"
                 "# their published 0.620 on ICEWS14 before spending GPU on full-scale runs.\n"
                 "TNT_FID=dict(rank=100,lr=.1,batch=1000,emb=.01,time=.01,freq=0.)\n"
                 "PAPER_TCE={'ICEWS14'", "TNT_HP")
    t = sub_once(t, "choices=['TeRDy','TCompoundE'],required=True", "choices=['TeRDy','TCompoundE','TNTComplEx'],required=True", "model choices")
    t = sub_once(t, "ap.add_argument('--hp-profile',choices=['preset','paper']", "ap.add_argument('--hp-profile',choices=['preset','paper','tnt_fid']", "hp-profile choices")
    t = sub_once(t, "    if args.rank:hp['rank']=args.rank",
                 "    if args.model=='TNTComplEx':hp.update(TNT_FID if args.hp_profile=='tnt_fid' else TNT_HP[args.dataset])\n"
                 "    if args.rank:hp['rank']=args.rank", "tnt hp")
    t = sub_once(t, "model=(TeRDy(sizes,hp['rank'],alpha=10) if args.model=='TeRDy' else TCompoundE(sizes,hp['rank'])).cuda()",
                 "model=build_backbone(args.model,sizes,hp['rank']).cuda()", "model build")
    t = sub_once(t, "er=N3(hp['emb'])",
                 "er=(OmegaTNT(hp['emb']) if args.model=='TNTComplEx' else N3(hp['emb']))", "regulariser")
    write(p, t)


def patch_ternary(rel, old, new):
    p = ROOT / rel
    t = read(p)
    t = sub_once(t, old, new, rel)
    write(p, t)


def add_import(rel, old, new):
    p = ROOT / rel
    t = read(p)
    if "build_backbone" in t:
        return
    t = sub_once(t, old, new, rel + " import")
    write(p, t)


def main():
    patch_models()
    patch_regularizers()
    patch_train()

    # --- two-line ternaries: replace with the factory ---------------------
    patch_ternary("code/knn/bucket_ranks.py",
                  'model = (TeRDy(sizes, args.rank, alpha=10.0) if args.backbone == "TeRDy"\n'
                  '               else TCompoundE(sizes, args.rank))',
                  'model = build_backbone(args.backbone, sizes, args.rank)')
    patch_ternary("code/knn/cp_only.py",
                  'model = (TeRDy(sizes, args.rank, alpha=10.0) if args.backbone == "TeRDy"\n'
                  '               else TCompoundE(sizes, args.rank))',
                  'model = build_backbone(args.backbone, sizes, args.rank)')
    patch_ternary("code/knn/dr_only.py",
                  'model = (TeRDy(sizes, args.rank, alpha=10.0) if args.backbone == "TeRDy"\n'
                  '               else TCompoundE(sizes, args.rank))',
                  'model = build_backbone(args.backbone, sizes, args.rank)')
    patch_ternary("code/knn/clean_eval.py",
                  'model = (TeRDy(sizes, args.rank) if args.backbone == "TeRDy"\n'
                  '               else TCompoundE(sizes, args.rank))',
                  'model = build_backbone(args.backbone, sizes, args.rank)')
    patch_ternary("code/knn/diag_filter_leak.py",
                  'model = (TeRDy(sizes, args.rank) if args.backbone == "TeRDy"\n'
                  '               else TCompoundE(sizes, args.rank))',
                  'model = build_backbone(args.backbone, sizes, args.rank)')

    # --- if/else blocks ---------------------------------------------------
    patch_ternary("code/knn/cache_scores.py",
                  'if args.backbone == "TeRDy":\n'
                  '        model = TeRDy((n_ent, n_pred, n_ent, n_ts), args.rank, alpha=args.alpha)\n'
                  '    else:\n'
                  '        model = TCompoundE((n_ent, n_pred, n_ent, n_ts), args.rank)',
                  'model = build_backbone(args.backbone, (n_ent, n_pred, n_ent, n_ts), args.rank)')
    patch_ternary("code/knn/cp_dr_lean.py",
                  'if args.backbone == "TeRDy":\n'
                  '        model = TeRDy(sizes, args.rank, alpha=args.alpha)\n'
                  '    else:\n'
                  '        model = TCompoundE(sizes, args.rank)',
                  'model = build_backbone(args.backbone, sizes, args.rank)')

    # --- cfg["model"] dispatch: route the unknown name to the factory -----
    for rel in ("code/knn/dense_knn_gpu.py", "code/knn/eval_backbone_test.py",
                "code/knn/dense_knn_stream.py", "code/knn/dense_knn_retune.py"):
        p = ROOT / rel
        t = read(p)
        t = sub_once(t, 'else:\n          raise SystemExit(f"unknown model {_arch!r} in {args.run}/config.json")'
                     if "dense_knn_stream" in rel or "dense_knn_retune" in rel or "dense_knn_gpu" in rel else
                     'else:\n          raise SystemExit(f"unknown model {_arch!r} in {args.run}/config.json")',
                     'else:\n          model = build_backbone(_arch, tuple(cfg["sizes"]), cfg["hp"]["rank"])',
                     rel + " arch dispatch")
        write(p, t)

    add_import("code/knn/bucket_ranks.py", "from models import TeRDy, TCompoundE",
               "from models import TeRDy, TCompoundE, build_backbone")
    add_import("code/knn/cp_only.py", "from models import TeRDy, TCompoundE",
               "from models import TeRDy, TCompoundE, build_backbone")
    add_import("code/knn/dr_only.py", "from models import TeRDy, TCompoundE",
               "from models import TeRDy, TCompoundE, build_backbone")
    add_import("code/knn/clean_eval.py", "from models import TCompoundE, TeRDy",
               "from models import TCompoundE, TeRDy, build_backbone")
    add_import("code/knn/diag_filter_leak.py", "from models import TCompoundE, TeRDy",
               "from models import TCompoundE, TeRDy, build_backbone")
    add_import("code/knn/dense_knn_gpu.py", "from models import TCompoundE, TeRDy",
               "from models import TCompoundE, TeRDy, build_backbone")
    add_import("code/knn/eval_backbone_test.py", "from models import TeRDy, TCompoundE",
               "from models import TeRDy, TCompoundE, build_backbone")
    add_import("code/knn/dense_knn_stream.py", "from models import TCompoundE, TeRDy",
               "from models import TCompoundE, TeRDy, build_backbone")
    add_import("code/knn/dense_knn_retune.py", "from models import TCompoundE, TeRDy",
               "from models import TCompoundE, TeRDy, build_backbone")
    print("patched")


if __name__ == "__main__":
    main()
