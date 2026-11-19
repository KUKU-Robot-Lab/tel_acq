# lerobot_il — 실기 원격조작 데이터 → LeRobot ACT/DP 모방학습 → 평가

OpenArm 양팔 + Inspire RH56F1 L/R, SenseGlove Nova + Meta Quest 3 텔레옵으로 모은 LeRobot 데이터셋을
ACT 와 Diffusion Policy 로 학습하고 평가하는 파이프라인. hdgp 의 다른 코드에 의존하지 않는다
(이 폴더만 떼어 넘겨도 된다).

## 순서

```
0. merge_policy_features.py ← motion_acq 의 팔·손(·목) 키를 action/observation.state 하나로 합침 (필수)
   schema.yaml 확인         ← 합친 결과의 이름·순서·단위·fps 와 대조
1. check_dataset.py        ← 형식·타이밍·값·action→state 추종 검사. FAIL 0 이어야 다음 단계
2. make_splits.py          ← 에피소드 단위 분할 (기본 10개 → 7/3, 파일럿 균형)
3. train_policy.sh OVERFIT=1 + offline_eval --set train --limit 1
                           ← 과적합 검사. 1개도 못 외우면 파이프라인 버그
4. train_policy.sh act / diffusion
5. offline_eval.py --set val --val-loss    ← 검증 loss + action 재현 오차
6. sim_rollout.py          ← 시뮬 담당자가 SimEnv 구현 후 성공률 (SIM_INTERFACE.md)
```

실기 리플레이(녹화 action 을 로봇에 그대로 재생해 같은 동작이 나오는지)는 수집 코드 쪽 `lerobot-replay`
(구버전 `python -m lerobot.replay`)를 쓴다. 로봇 설정 이름은 수집 코드 확인 후 채운다. **실기 동작이므로 사람이 지켜보며 실행.**

## 파일

| 파일 | 역할 | 의존 |
|---|---|---|
| `schema.yaml` | 수집·학습·시뮬이 공유하는 데이터 계약 (초안) | – |
| `merge_policy_features.py` | motion_acq 원본 → 학습용 복사본 (손·목을 action/state 에 합침) | numpy, pandas, pyarrow |
| `COLLECTION_PROTOCOL.md` | 파일럿 3명 공통 수집 규약 (초안) | – |
| `SIM_INTERFACE.md` | 시뮬 평가 명세 (시뮬 담당자 전달용) | – |
| `lerobot_io.py` | LeRobot v2.1/v3.0 parquet 리더 | numpy, pandas, pyarrow, pyyaml |
| `check_dataset.py` | 데이터 검사 | 위와 같음 |
| `make_splits.py` | 분할 → `splits/*.json` | 위와 같음 |
| `make_fake_dataset.py` | 가짜 데이터셋 (`--bug swap/drop/dead` 로 검사기 시험) | 위와 같음 |
| `train_policy.sh` | `lerobot-train` 래퍼, 실행 설정을 `<out>.run.json` 으로 남김 | lerobot |
| `offline_eval.py` | 오프라인 평가 (action MSE, 검증 loss, 예측 CSV) | lerobot, torch |
| `sim_rollout.py` | 시뮬 롤아웃 루프 + `SimEnv` 프로토콜 + `replay` 가짜 환경 | lerobot, torch |

## 파일럿 기록

motion_acq 콘솔의 "파일럿" 칸은 손 보정 파일 이름에만 쓰이고 녹화 데이터에는 남지 않는다.
**녹화는 파일럿마다 따로 시작**(출력 폴더 1개 = 파일럿 1명)하고, 합칠 때 이름을 준다:

```bash
python merge_policy_features.py --src outputs/arm4090_YYYYMMDD_HHMMSS --dst ~/il_data/youngseok_01 --pilot youngseok [--failed 3,5]
```
`meta/pilots.json` 이 자동 생성된다 (`--failed` 에 없는 에피소드는 성공).

## 자가 검증 / 서버 첫 실행

lerobot 없이 되는 단계(컴파일·검사·버그 탐지·합치기·분할)는 `bash _wsl_selftest.sh <python>` 한 줄로 확인한다
(로컬 WSL 에서 통과). 학습·평가 단계는 아직 실행 안 함:

```bash
pip show lerobot | head -2                 # 버전 기록 (CLI·모듈 경로가 버전마다 다름)
python make_fake_dataset.py --out /tmp/fake_ok
python check_dataset.py --root /tmp/fake_ok                    # 기대: FAIL 0
for b in swap drop dead; do
  python make_fake_dataset.py --out /tmp/fake_$b --bug $b
  python check_dataset.py --root /tmp/fake_$b | grep -E "FAIL|WARN"   # 기대: swap→tracking FAIL, drop→timing WARN, dead→values WARN
done
python make_splits.py --root /tmp/fake_ok --use 10 --val 3
lerobot-train --help | grep -E "dataset.episodes|push_to_hub|save_freq"   # train_policy.sh 플래그 확인
```

가짜 데이터에는 영상과 LeRobot 통계(meta/stats)가 없어 학습·평가 단계는 **실제 샘플 에피소드**로 처음 확인한다.

## 결과 해석 원칙

- 실패 결과를 방법론의 근거로 쓰려면 1(검사 FAIL 0)과 3(과적합 통과)이 먼저 기록돼 있어야 한다.
- 오프라인 지표(val loss, action MSE)는 성공률을 대신하지 못한다. 낮아도 실제 수행은 실패할 수 있다.
- 에피소드별·파일럿별 오차를 같이 본다. 특정 파일럿 에피소드만 크면 시연 편차 문제다.

## 사수 답변 (확정)

| 항목 | 답 | 반영 |
|---|---|---|
| 과제 | 컵 2개: 각각 잡기 → 붓기 → 제자리 정지 (쉐이커 아님) | `SIM_INTERFACE.md` §4, `COLLECTION_PROTOCOL.md` |
| 분할 | 7/3 고정 아님, 예시 | `make_splits.py` 인자로 조절 |
| 영상 | 필수 | `schema.yaml` cameras |
| 수집 코드 | `kukulab/motion_acq` (5080·4090 PC) | `schema.yaml` 은 이 코드 기준으로 확정 |
| 기존 데이터·학습 결과 | 없음 (기존 데이터는 영상 없음). 처음부터 | – |
| 서버 경로 | `rl_ws` 또는 home 아래 새 디렉터리 | `train_policy.sh --out` |
| 시작 자세 | 지난번 원격조작 시작 자세 | `COLLECTION_PROTOCOL.md` |

## motion_acq 코드에서 확인한 것 (@01dc218)

- 팔: `action`/`observation.state` 14차원, 이름 `openarm_{left,right}_joint1..7.pos`, rad
- 손: **별도 키** `action.hand.<side>`, `observation.hand.<side>.state` 6차원, `{l,r}_hj_thumb_1, thumb_2, index_1, middle_1, ring_1, pinky_1`, **rad**
- 목: `action.head`, `observation.head.state` (pan, tilt). 머리 카메라를 움직이므로 녹화 중 목을 쓰면 `--head` 로 포함
- 상태 플래그 `observation.hand.<side>.status` (1 = running). 손이 끊긴 구간은 값이 0 으로 채워질 수 있음
- 카메라: arm4090 머리 D435i 1대, 848x480, 30 fps. 학습 키 이름은 첫 녹화본 `meta/info.json` 으로 확정
- lerobot 버전 고정 `0.5.1` (포맷 v3.0). 서버 학습 환경도 같은 버전 사용

남은 TBD: 성공 판정, 시뮬 담당자·시뮬 모델, 카메라 키 이름(첫 녹화본), 목 포함 여부.
