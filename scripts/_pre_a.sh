cd /root/dsr || exit 3
echo "== choices check =="
python3 code/knn/clean_eval.py --help 2>&1 | grep -o "TNTComplEx" | head -1
echo "== ckpts =="
ls -1 runs/tntcomplex_*/best.pt 2>/dev/null | wc -l
echo "== disk =="
df -h / | tail -1
echo "== gpu =="
nvidia-smi --query-gpu=memory.used --format=csv,noheader
