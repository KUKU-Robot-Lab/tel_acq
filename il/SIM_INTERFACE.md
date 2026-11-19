# 시뮬레이터 평가 인터페이스 명세 (시뮬 담당자 전달용)

실제 로봇 원격조작 데이터로 학습한 ACT/DP 정책을 시뮬레이터에서 돌려 성공률을 낸다.
정책은 **녹화 때와 같은 관측이 들어와야** 의미 있는 행동을 낸다. 이 문서는 시뮬레이터가 맞춰야 할 것을 정리한다.
시뮬레이터 종류(Isaac, MuJoCo 등)와 로봇 모델링은 자유다.

> 상태: DRAFT. `TBD` 는 데이터 수집 코드와 사수 확인 후 확정한다. 확정값은 `schema.yaml` 이 기준이다.

## 1. 구현할 것

`sim_rollout.py` 의 `SimEnv` 프로토콜을 만족하는 클래스 하나.

```python
class MyShakerEnv:
    fps = 30            # 데이터셋 fps 와 같아야 함 (schema.yaml dataset.fps)
    max_steps = 1800    # 에피소드 최대 길이 (예: 60 s)
    def reset(self, seed: int) -> dict: ...
    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]:  # obs, done, {"success": bool}
```

실행: `python sim_rollout.py --ckpt <pretrained_model> --env my_pkg.my_env:MyShakerEnv --episodes 20`

## 2. 행동 (정책 → 시뮬)

| 항목 | 값 |
|---|---|
| 형태 | float32 `(26,)`, 순서는 `schema.yaml` `vectors.action.names` |
| 의미 | **절대 관절 위치 목표** (델타 아님). 매 스텝 PD 목표로 넣는다 |
| 팔 0–13 | OpenArm left j1–7, right j1–7, rad |
| 손 14–25 | 손당 6채널 little, ring, middle, index, thumb_bend, thumb_rot. 단위 TBD (Inspire 0–1000, 1000=펴짐 가능성 높음) |
| 제어 주기 | 1/fps 마다 1회. 물리 substep 은 자유 |

손 채널 → URDF 구동 관절 매핑은 `schema.yaml` `sim_hand_mapping` 에 있다. 나머지 손가락 관절은 mimic 으로 따라온다.
0–1000 ↔ rad 변환식은 실기 캘리브레이션 값이 필요하다(TBD).

## 3. 관측 (시뮬 → 정책)

| 키 | 형태 | 내용 |
|---|---|---|
| `observation.state` | float32 `(26,)` | 측정 관절 위치. action 과 같은 순서·단위 |
| `observation.images.<cam>` | uint8 `(H, W, 3)` RGB | 정책이 영상을 쓰는 경우만. 키·해상도·카메라 위치 TBD |

- 영상 정책이면 카메라 **위치·자세·화각·해상도를 실기와 맞춰야** 한다. 렌더링이 실기와 많이 다르면
  성공률 0 은 정책이 아니라 영상 차이 때문일 수 있다. 결과 보고 시 함께 적는다.
- 상태만 쓰는 정책이면 위 표의 첫 줄만 있으면 된다.
- 실기 손은 측정값에 지연(수십 ms)이 있다. 시뮬은 그대로 둬도 되지만 차이가 있다는 것을 기억한다.

## 4. 장면과 초기 상태

| 항목 | 값 |
|---|---|
| 과제 | 컵 2개를 양손으로 각각 잡기 → 한 컵에서 다른 컵으로 붓기 → 제자리에서 멈추기 |
| 로봇 시작 자세 | 수집 때 텔레옵 시작 자세와 동일 (`COLLECTION_PROTOCOL.md`) |
| 물체 시작 위치 | 수집 때 범위 안에서 `seed` 로 무작위. 범위 TBD |
| 성공 판정 | TBD. 제안: 두 컵 모두 들림 + 붓는 컵이 기울어진 상태에서 입구가 받는 컵 위에 있음 + 끝에 정지. 액체 시뮬이 없으면 입자 대신 이 기하 조건으로 판정 |
| 영상 | 필수. 카메라 위치·해상도를 실기와 맞춘다 (§3) |
| 종료 | 성공 후 N 스텝 유지, 또는 `max_steps` |

## 5. 평가 규약

- 에피소드 수 ≥ 20, seed 는 `0..N-1` 고정 (정책 간 비교 시 같은 seed 사용).
- 결과물: `sim_eval.json` (성공률, 에피소드별 성공·스텝 수). 가능하면 영상 몇 개.
- 시뮬 없이 루프만 확인: `--env replay --root <dataset> --episode 0`

## 6. 보고할 때 같이 적을 것

시뮬 종류·버전, 로봇 모델 출처, 카메라 설정, 손 단위 변환식, 물리 파라미터(마찰, 게인).
실패의 원인을 정책 탓으로 돌릴 수 있는지 판단하는 근거가 된다.
