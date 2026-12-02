#!/bin/bash
cd /root/dsr || exit 1
echo "=== eval_s0 log"
cat work/pub_tce_eval_s0.log 2>/dev/null | head -40
echo "=== scan_s0 log"
head -20 work/pub_tce_scan_s0.log 2>/dev/null
echo "=== data dir"
ls -l data/ 2>/dev/null | head
echo "=== pubdata"
ls -l pubdata/ pubdata/GDELT/ 2>/dev/null | head -12
echo "=== script data paths"
grep -n "data/GDELT_public\|pubdata\|--data" scripts/_pub_tce.sh | head -20