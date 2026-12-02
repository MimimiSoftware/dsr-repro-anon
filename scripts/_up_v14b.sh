#!/usr/bin/env bash
# GitHub release assets are capped at 2 GiB each, so the 12 checkpoints are
# uploaded as four parts. Token comes from the environment (GH_TOK).
set -u
cd /root/dsr || exit 3
: "${GH_TOK:?GH_TOK not set}"
REL=459332856
URL="https://uploads.github.com/repos/anonymous/dsr-repro/releases/${REL}/assets"
AUTH="Authorization: token ${GH_TOK}"

up() {  # up <file> <mime>
  local f="$1" m="$2"
  echo "=== up $f $(date -Iseconds) $(du -h "$f" | cut -f1) ==="
  curl -sS --retry 3 -X POST -T "$f" "${URL}?name=$(basename "$f")" \
    -H "${AUTH}" -H "Content-Type: ${m}" -H "Accept: application/vnd.github+json" \
    > "work/up_$(basename "$f").json" 2>"work/up_$(basename "$f").err"
  echo "curl_exit=$?"
  grep -o '"id":[0-9]*' "work/up_$(basename "$f").json" | head -1
  grep -o '"size":[0-9]*' "work/up_$(basename "$f").json" | head -1
  grep -o '"state":"[a-z]*"' "work/up_$(basename "$f").json" | head -1
  head -c 200 "work/up_$(basename "$f").err"
  echo
}

# 1) ICEWS14, three seeds (~1.1 GB)
tar czf p_ICEWS14.tar.gz runs/tcompounde_paper_ICEWS14_seed0 runs/tcompounde_paper_ICEWS14_seed1 runs/tcompounde_paper_ICEWS14_seed2
up p_ICEWS14.tar.gz application/gzip

# 2) ICEWS05-15 seeds 0+1 (~1.8 GB, just under the 2 GiB cap)
tar czf p_ICEWS05-15_s01.tar.gz runs/tcompounde_paper_ICEWS05-15_seed0 runs/tcompounde_paper_ICEWS05-15_seed1
up p_ICEWS05-15_s01.tar.gz application/gzip

# 3) ICEWS05-15 seed 2 (~0.9 GB)
tar czf p_ICEWS05-15_s2.tar.gz runs/tcompounde_paper_ICEWS05-15_seed2
up p_ICEWS05-15_s2.tar.gz application/gzip

# 4) GDELT public + D-clean, six seeds (~0.3 GB)
tar czf p_GDELT.tar.gz runs/tcompounde_paper_GDELTpub_seed0 runs/tcompounde_paper_GDELTpub_seed1 runs/tcompounde_paper_GDELTpub_seed2 runs/tcompounde_paper_GDELTdclean_seed0 runs/tcompounde_paper_GDELTdclean_seed1 runs/tcompounde_paper_GDELTdclean_seed2
up p_GDELT.tar.gz application/gzip

sha256sum p_*.tar.gz > SHA256SUMS_tce_paper.txt
up SHA256SUMS_tce_paper.txt text/plain

echo CKPT_UPLOAD_ALL_DONE
