#!/usr/bin/env bash
# LeRobot ACT / Diffusion Policy 학습 래퍼. split JSON 의 train 에피소드만 쓴다.
#
# 사용
#   ./train_policy.sh act       splits/use10_val3_ho0_seed0.json
#   ./train_policy.sh diffusion splits/use10_val3_ho0_seed0.json
#   OVERFIT=1 ./train_policy.sh act splits/....json      # 과적합 검사: train 첫 에피소드 1개만
#
# 환경변수
#   REPO_ID   데이터셋 repo_id (기본: info 에서 못 읽으므로 local/<폴더명>)
#   STEPS BATCH SEED SAVE_FREQ OUT_BASE GPU   (기본값 아래)
#   EXTRA     lerobot-train 에 그대로 붙일 추가 인자 (예: "--policy.chunk_size=50")
#
# LeRobot 버전마다 CLI 진입점/플래그가 조금씩 다르다. 실행 전 server 에서
#   lerobot-train --help | head   로 플래그를 확인하고, 다르면 EXTRA 또는 이 파일을 고친다.
set -euo pipefail

POLICY=${1:?policy: act|diffusion}
SPLIT=${2:?split json}
HERE=$(cd "$(dirname "$0")" && pwd)

read -r ROOT TRAIN_EPS FIRST_EP < <(python - "$SPLIT" <<'PY'
import json, sys
s = json.load(open(sys.argv[1], encoding="utf-8"))
print(s["dataset_root"], json.dumps(s["train"]).replace(" ", ""), s["train"][0])
PY
)

if [[ "${OVERFIT:-0}" == "1" ]]; then
  EPS="[$FIRST_EP]"; MODE=overfit
  DEF_STEPS=10000
else
  EPS="$TRAIN_EPS"; MODE=train
  case "$POLICY" in act) DEF_STEPS=50000 ;; diffusion) DEF_STEPS=100000 ;; *) DEF_STEPS=50000 ;; esac
fi

STEPS=${STEPS:-$DEF_STEPS}
BATCH=${BATCH:-8}
SEED=${SEED:-1000}
SAVE_FREQ=${SAVE_FREQ:-$(( STEPS / 5 ))}
REPO_ID=${REPO_ID:-local/$(basename "$ROOT")}
SPLIT_NAME=$(basename "$SPLIT" .json)
NAME="${POLICY}_${MODE}_${SPLIT_NAME}_$(date +%m%d_%H%M)"
OUT=${OUT_BASE:-$HERE/outputs}/$NAME
export CUDA_VISIBLE_DEVICES=${GPU:-${CUDA_VISIBLE_DEVICES:-0}}

if command -v lerobot-train >/dev/null 2>&1; then
  ENTRY=(lerobot-train)
else
  ENTRY=(python -m lerobot.scripts.train)   # 구버전 (<0.3)
fi

PUSH_FLAG=()
if "${ENTRY[@]}" --help 2>/dev/null | grep -q "push_to_hub"; then
  PUSH_FLAG=(--policy.push_to_hub=false)
fi

mkdir -p "$(dirname "$OUT")"
# 재현용 기록: 어떤 split·에피소드·설정으로 돌렸는지
cat > "$OUT.run.json" <<EOF
{"policy":"$POLICY","mode":"$MODE","split":"$(realpath "$SPLIT")","episodes":$EPS,
 "steps":$STEPS,"batch":$BATCH,"seed":$SEED,"root":"$ROOT","repo_id":"$REPO_ID",
 "extra":"${EXTRA:-}","git":"$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo none)"}
EOF

set -x
"${ENTRY[@]}" \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$ROOT" \
  --dataset.episodes="$EPS" \
  --policy.type="$POLICY" \
  --policy.device=cuda \
  "${PUSH_FLAG[@]}" \
  --output_dir="$OUT" \
  --job_name="$NAME" \
  --steps="$STEPS" \
  --batch_size="$BATCH" \
  --save_freq="$SAVE_FREQ" \
  --seed="$SEED" \
  --wandb.enable=false \
  ${EXTRA:-}
set +x
echo "완료: $OUT"
if [[ "$MODE" == "overfit" ]]; then
  echo "과적합 확인: python $HERE/offline_eval.py --ckpt $OUT/checkpoints/last/pretrained_model --split $SPLIT --set train --limit 1"
else
  echo "평가: python $HERE/offline_eval.py --ckpt $OUT/checkpoints/last/pretrained_model --split $SPLIT --set val --val-loss"
fi
