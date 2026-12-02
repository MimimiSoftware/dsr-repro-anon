from pathlib import Path

targets = {
    'code/knn/bucket_ranks.py': 'TeRDy(sizes',
    'code/knn/cp_only.py': 'TeRDy(sizes',
    'code/knn/dr_only.py': 'TeRDy(sizes',
    'code/knn/clean_eval.py': 'TeRDy(sizes',
    'code/knn/diag_filter_leak.py': 'TeRDy(sizes',
    'code/knn/cache_scores.py': 'TeRDy((n_ent',
    'code/knn/cp_dr_lean.py': 'TeRDy(sizes',
    'code/knn/dense_knn_gpu.py': 'unknown model',
    'code/knn/eval_backbone_test.py': 'unknown model',
    'code/knn/dense_knn_stream.py': 'unknown model',
    'code/knn/dense_knn_retune.py': 'unknown model',
}
for rel, key in targets.items():
    lines = Path(rel).read_text(encoding='utf-8').splitlines()
    print('==', rel)
    for i, L in enumerate(lines):
        if key in L:
            for j in range(i, min(i + 3, len(lines))):
                print('  ', j + 1, repr(lines[j]))
            print('  ---')
