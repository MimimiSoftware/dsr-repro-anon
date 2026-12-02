#!/usr/bin/env bash
# Upload the 12 TCompoundE paper-config checkpoints to the new v1.4 release.
# Token is passed through the environment (GH_TOK); nothing is written to disk.
set -u
cd /root/dsr || exit 3
: "${GH_TOK:?GH_TOK not set}"
REL=459332856
URL="https://uploads.github.com/repos/anonymous/dsr-repro/releases/${REL}/assets"
AUTH="Authorization: token ${GH_TOK}"

echo "=== ckpts $(date -Iseconds) ==="
# -T streams from disk; --data-binary would read the whole 3.8 GB into RAM and OOM
curl -sS --retry 3 -X POST -T tce_paper_ckpts.tar.gz "${URL}?name=tce_paper_ckpts.tar.gz" \
  -H "${AUTH}" \
  -H "Content-Type: application/gzip" \
  -H "Accept: application/vnd.github+json" > /root/dsr/work/up_ckpt.json 2>/root/dsr/work/up_ckpt.err
echo "curl_exit=$?"

echo "=== sha256 $(date -Iseconds) ==="
curl -sS -X POST "${URL}?name=tce_paper_ckpts.tar.gz.sha256" \
  -H "${AUTH}" \
  -H "Content-Type: text/plain" \
  -H "Accept: application/vnd.github+json" \
  --data-binary @tce_paper_ckpts.tar.gz.sha256 > /root/dsr/work/up_sha.json 2>/root/dsr/work/up_sha.err
echo "curl_exit=$?"

head -c 300 /root/dsr/work/up_ckpt.json; echo
head -c 200 /root/dsr/work/up_sha.json; echo
echo UPLOAD_DONE
