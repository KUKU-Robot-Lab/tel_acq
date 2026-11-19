#!/usr/bin/env bash
# lerobot 없이 되는 단계 자가 검증. 사용: bash _wsl_selftest.sh [python]
P=${1:-/opt/il/bin/python}
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")"
for f in *.py; do $P -m py_compile "$f" || echo "COMPILE FAIL $f"; done
echo "=== compile done"
rm -rf /tmp/fake_*
$P make_fake_dataset.py --out /tmp/fake_ok >/dev/null
echo "=== check fake_ok (기대 FAIL 0)"
$P check_dataset.py --root /tmp/fake_ok | grep -vE "^\[INFO\] tracking"; echo "check exit=${PIPESTATUS[0]}"
for b in swap drop dead; do
  echo "=== bug $b"
  $P make_fake_dataset.py --out /tmp/fake_$b --bug $b >/dev/null || echo "MAKE FAIL"
  $P check_dataset.py --root /tmp/fake_$b | grep -E "FAIL|WARN|요약"; echo "check exit=${PIPESTATUS[0]}"
done
echo "=== raw (motion_acq 구조) → merge → check"
$P make_fake_dataset.py --out /tmp/fake_raw --raw >/dev/null || echo "MAKE FAIL"
$P check_dataset.py --root /tmp/fake_raw | grep -E "FAIL|요약"; echo "raw check exit=${PIPESTATUS[0]} (기대: 합치기 전이라 FAIL)"
rm -f /tmp/fake_raw/meta/pilots.json   # motion_acq 원본에는 pilots.json 이 없다
$P merge_policy_features.py --src /tmp/fake_raw --dst /tmp/fake_merged --pilot youngseok --failed 2,7; echo "merge exit=$?"
$P merge_policy_features.py --src /tmp/fake_raw --dst /tmp/fake_bad --failed 99 --pilot x >/dev/null 2>&1; echo "잘못된 --failed exit=$? (기대 1)"
$P check_dataset.py --root /tmp/fake_merged | grep -E "FAIL|WARN|요약"; echo "merged check exit=${PIPESTATUS[0]}"
$P - <<'EOF'
import numpy as np, pandas as pd, glob
a = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob('/tmp/fake_merged/data/*/*.parquet')))
b = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob('/tmp/fake_ok/data/*/*.parquet')))
x, y = np.stack(a['action']), np.stack(b['action'])
print('merged == 원래 26차원:', x.shape == y.shape and np.allclose(x, y))
EOF
echo "=== splits"
$P make_splits.py --root /tmp/fake_merged --use 10 --val 3 --name selftest; echo "splits exit=$?"
