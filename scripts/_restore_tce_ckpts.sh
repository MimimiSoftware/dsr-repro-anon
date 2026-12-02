#!/usr/bin/env bash
# Re-fetch the 12 paper-HP TCompoundE checkpoints from release v1.4-tce-paper.
# They were deleted from this box earlier to relieve disk pressure; the release
# assets are the source of truth.
set -u
cd /root/dsr || exit 3
: "${GH_TOK:?GH_TOK not set}"
REL=459332856
URL="https://uploads.github.com/repos/anonymous/dsr-repro/releases/${REL}"
AUTH="Authorization: token ${GH_TOK}"
mkdir -p work/v14 && cd work/v14 || exit 3

for name in p_ICEWS14.tar.gz p_ICEWS05-15_s01.tar.gz p_ICEWS05-15_s2.tar.gz p_GDELT.tar.gz; do
  if [ -f "$name" ]; then echo "[skip] $name"; continue; fi
  id=$(curl -sS -H "$AUTH" -H "Accept: application/vnd.github+json" \
        "https://api.github.com/repos/anonymous/dsr-repro/releases/${REL}/assets" \
        | python3 -c "import sys,json;print({a['name']:a['id'] for a in json.load(sys.stdin)}['$name'])")
  echo "[get] $name asset=$id"
  curl -sSL --retry 3 -H "$AUTH" -H "Accept: application/octet-stream" \
    "https://api.github.com/repos/anonymous/dsr-repro/releases/assets/${id}" -o "$name"
  ls -l "$name"
done

cd /root/dsr
for name in p_ICEWS14.tar.gz p_ICEWS05-15_s01.tar.gz p_ICEWS05-15_s2.tar.gz p_GDELT.tar.gz; do
  tar xzf "work/v14/$name"
done
echo "[restored]"
ls -1 runs/tcompounde_paper_*/best.pt | wc -l
du -sh runs/tcompounde_paper_*
df -h / | tail -1
echo CKPT_RESTORE_DONE
