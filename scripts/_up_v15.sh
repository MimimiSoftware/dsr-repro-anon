#!/usr/bin/env bash
# Package the 12 TNTComplEx checkpoints into <2 GiB pieces and upload them to the
# v1.5-tnt release.  GitHub rejects any single asset >= 2 GiB.
set -u
cd /root/dsr || exit 3
: "${GH_TOK:?GH_TOK not set}"
REL="${REL:?REL not set}"
URL="https://uploads.github.com/repos/anonymous/dsr-repro/releases/${REL}/assets"
AUTH="Authorization: token ${GH_TOK}"
mkdir -p work/tntpkg && cd work/tntpkg || exit 3

pk() {  # pk <name> <run dirs...>
  name="$1"; shift
  [ -f "$name" ] && { echo "[skip] $name"; return 0; }
  tar czf "$name" -C /root/dsr "$@" || return 3
  echo "[pkg] $name $(stat -c%s "$name") B"
}

pk p1_TNT_ICEWS14.tar.gz runs/tntcomplex_ICEWS14_seed0 runs/tntcomplex_ICEWS14_seed1 runs/tntcomplex_ICEWS14_seed2
pk p2_TNT_ICEWS0515_s0.tar.gz runs/tntcomplex_ICEWS05-15_seed0
pk p3_TNT_ICEWS0515_s1.tar.gz runs/tntcomplex_ICEWS05-15_seed1
pk p4_TNT_ICEWS0515_s2.tar.gz runs/tntcomplex_ICEWS05-15_seed2
pk p5_TNT_GDELT.tar.gz runs/tntcomplex_GDELTpub_seed0 runs/tntcomplex_GDELTdclean_seed0

for f in p1_TNT_ICEWS14.tar.gz p2_TNT_ICEWS0515_s0.tar.gz p3_TNT_ICEWS0515_s1.tar.gz \
         p4_TNT_ICEWS0515_s2.tar.gz p5_TNT_GDELT.tar.gz; do
  echo "=== up $f $(date -Iseconds) $(stat -c%s "$f") B ==="
  curl -sS --retry 3 -X POST -T "$f" "${URL}?name=${f}" \
    -H "${AUTH}" -H "Content-Type: application/gzip" \
    -H "Accept: application/vnd.github+json" \
    | python3 -c "import sys,json; d=json.load(sys.stdin); print('  state=%s size=%s name=%s' % (d.get('state'), d.get('size'), d.get('name')))" \
    || echo "  [warn] upload failed $f"
  df -h / | tail -1
done

sha256sum p1_TNT_ICEWS14.tar.gz p2_TNT_ICEWS0515_s0.tar.gz p3_TNT_ICEWS0515_s1.tar.gz \
          p4_TNT_ICEWS0515_s2.tar.gz p5_TNT_GDELT.tar.gz > SHA256SUMS_tnt.txt
cat SHA256SUMS_tnt.txt
curl -sS --retry 3 -X POST -T SHA256SUMS_tnt.txt "${URL}?name=SHA256SUMS_tnt.txt" \
  -H "${AUTH}" -H "Content-Type: text/plain" -H "Accept: application/vnd.github+json" \
  | head -c 160; echo
echo TNT_UPLOAD_ALL_DONE
