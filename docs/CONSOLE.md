최신버전 주소
https://claude.ai/artifact/J867FUho4dybTmgaFwNzfH

cd ~/bumsu/motion_acq rsync -a user@192.168.0.40:bumsu/motion_acq_vision/outputs/arm4090_<ts>_video outputs/.venv/bin/macq merge-video outputs/arm4090_<ts> --video outputs/arm4090_<ts>_video.venv/bin/macq check-data outputs/arm4090_<ts>_merged

# macq 콘솔 사용 설명서 (arm4090)

macq 콘솔은 데이터 수집에 쓰는 프로그램 여러 개를 창 하나에서 켜고 끄는 운영자 화면이다. Quest 헤드셋, 목(Dynamixel), 센서 글러브(Nova 2), OpenArm 양팔, RH56F1 양손, 녹화기를 각각 카드 하나로 보여 준다. 터미널을 여러 개 띄울 필요 없이 버튼을 누르면 콘솔이 정해진 명령을 대신 실행하고 상태를 읽어 화면에 표시한다.

이 문서는 `~/bumsu/motion_acq` 사본(브랜치 `bumsu/wrist-cam`) 기준이다. 원본 `~/rl_ws/motion_acq` 와 다른 점은 [원본과 다른 점](#원본과-다른-점)에 모았다. 근거 코드 위치는 `파일:줄` 로 적었다(11.17 작업 트리 기준).

## 목차

1. [실행과 종료](#실행과-종료)
2. [동작 구조](#동작-구조)
3. [화면 구성](#화면-구성)
4. [실기 녹화 표준 순서](#실기-녹화-표준-순서)
5. [카드별 기능](#카드별-기능)
6. [실기 확인과 시작 걸림돌](#실기-확인과-시작-걸림돌)
7. [정지 계열](#정지-계열)
8. [fake 모드](#fake-모드)
9. [설정 항목](#설정-항목)
10. [로그와 파일](#로그와-파일)
11. [문제 해결](#문제-해결)
12. [원본과 다른 점](#원본과-다른-점)
13. [소스 지도](#소스-지도)

---

## 실행과 종료

### 띄우기

```bash
cd ~/bumsu/motion_acq
MACQ_STATION=arm4090 .venv/bin/macq console --real      # 실기
MACQ_STATION=arm4090 .venv/bin/macq console             # fake(기본값): 실물을 건드리지 않는다
```

| 옵션 | 뜻 |
|---|---|
| `--real` / `--fake` | 실기 또는 가짜 모드. 둘 중 하나, 기본은 fake |
| `--port N` | 서버 포트. 기본 8790 |
| `--no-window` | 서버만 띄우고 창은 열지 않는다 |
| `--install-desktop` | 앱 메뉴에 "macq 콘솔 (arm4090)" 항목을 만들고 끝낸다. 메뉴 항목은 항상 `--real` 로 실행한다 |

- `MACQ_STATION` 이 비어 있으면 "unknown station" 으로 끝난다 (`console/launcher.py:152-156`).
- 서버는 `http://127.0.0.1:8790/` 에만 열린다. 다른 PC 에서는 접속할 수 없다.
- 창은 Chrome 앱 창(`--app`, 창 이름 `macq-console`)으로 따로 뜬다 (`launcher.py:68-81`). Chrome 이 없으면 주소만 출력하니 브라우저로 열면 된다.
- ssh 로 띄워도 화면(`DISPLAY=:0`)을 스스로 찾는다 (`launcher.py:48-65`).
- 같은 포트에 콘솔이 이미 떠 있으면 새로 띄우지 않고 창만 다시 연다 (`launcher.py:160-166`).

### 끄기

| 방법 | 결과 |
|---|---|
| 창 닫기(X) | 창만 닫힌다. 서버와 로봇은 그대로다. 같은 명령을 다시 실행하면 창이 다시 열린다 |
| [콘솔 종료] 버튼 / Ctrl+C | 새 시작을 막고, 모든 단위를 안전 자세로 보낸 뒤 끝낸다(아래 순서) |
| Ctrl+C 두 번 | 남은 단위를 감독하지 않고 놓아 둔다. Enter 를 기다리던 팔은 모터를 끈다. 쓰지 않는다 |

[콘솔 종료] 순서 (`launcher.py:125-140`, `core.py:1077-1099`):

1. 새 시작을 막고 승인 대기 중인 명령을 지운다.
2. 방향 확인을 끈다.
3. [모두 정지]와 같은 순서로 모든 단위에 SIGINT 를 한 번 보낸다.
4. 모두 끝날 때까지 기다린다. 이 동안에도 창은 쓸 수 있다(Enter 질문에 답할 수 있다).
5. 장갑 드라이버와 SenseCom 을 `scripts/nova2.sh down` 으로 내린다. 로봇 손 노드가 아직 돌면 장갑은 남겨 둔다.
6. 서버를 내린다.

### 이전 콘솔이 남긴 프로세스

콘솔이 띄운 프로세스 목록은 `logs/console/running.json` 에 계속 적힌다. 콘솔이 비정상으로 죽은 뒤 다시 띄우면 PID 와 시작 시각이 같은 프로세스를 "이전 콘솔이 남긴 것"으로 보고 창 위에 빨간 막대로 보여 준다. [정지 (SIGINT)]로 내리기 전까지 같은 종류의 단위는 시작할 수 없다 (`supervisor.py:269-295`, `gates.py:54-55`).

---

## 동작 구조

```
Chrome 앱 창 (web/index.html, console.js)
   │  GET /api/stream (0.5 s 마다 상태)   POST /api/start · stop · key · action ...
   ▼
서버 server.py (aiohttp, 127.0.0.1:8790)
   ▼
Console core.py ── 단위 만들기(units.py) · 걸림돌 검사(gates.py) · 실기 승인 · 작업(job) · 설정
   │                                                   ▲
   ▼                                                   │ 2.5 s / 6 s 마다 상태 조사
Supervisor supervisor.py ── 자식 프로세스 실행·신호·키 입력      probes.py (adb, CAN, 포트, 장갑, ROS)
   ▼
실제 프로그램: macq quest-view · macq head · macq teleop-real · macq teleop-record
               ros2 run motion_acq_hand hand_node · RH56F1 EtherCAT 드라이버
               scripts/quest_usb.sh · scripts/nova2.sh
```

- **단위(unit)**: 콘솔이 띄우는 프로그램 하나. `quest_view`, `head`, `arm`, `arm_right`, `arm_left`, `record`, `hand_right`, `ecat_right` 같은 이름(key)이 붙는다.
- **작업(job)**: 여러 단계를 차례로 실행하는 묶음. Quest [연결], 장갑 [연결], 혼자 녹화, 전체 시작이 job 이다. 결과 문구는 해당 카드에 남는다.
- **Supervisor**: 단위마다 새 프로세스 그룹을 만든다. 머리·팔·녹화처럼 키를 받는 단위는 가상 터미널(pty)로 띄워서 창의 Space·R·Q·H·Enter 를 그 프로그램의 키보드 입력으로 넘긴다 (`supervisor.py:95-183`).
- **probes**: 읽기만 하는 상태 조사. 2.5 초마다 Quest(adb), 65432 포트 사용자, 정면 설정, CAN 상태와 점유자, 목 포트, 장갑, 외부 손 드라이버를 본다. 6 초마다 ROS 도메인(실기 126, fake 177)의 토픽과 발행자를 본다 (`probes.py:410-458`).
- 머리와 손 프로그램은 자기 상태를 UDP 로 콘솔에 복사해 보낸다(목 47131, 오른손 47141, 왼손 47142). 콘솔은 2 초보다 오래된 값은 없는 것으로 본다 (`units.py:31-32`).
- API 의 POST 는 헤더 `X-Macq-Console: 1` 이 있어야 받는다. 다른 웹 페이지가 콘솔을 조작하지 못하게 막는 장치다 (`server.py:31-45`).

---

## 화면 구성

```
┌ macq 콘솔 ─ arm4090 ─ [FAKE|실기] (연결됨)(CAN UP)(s2r CAN 비어 있음)(RT 98)(손 드라이버·도메인 126 2/2)  파일럿[  ] ☀ [콘솔 종료] ┐
│ (빨간 알림 막대: 이전 콘솔 잔여 / Enter 질문 / 팔 복구 버튼)                                                    │
│ 조작자:        [머리 Quest]                                                  │ 오른쪽 패널         │
│                [목 Dynamixel]                                                │ (누른 카드의        │
│      [왼손 장갑 Nova 2]                      [오른손 장갑 Nova 2]              │  자세한 상태,       │
│ 로봇:  [로봇 왼팔]        [전체 시작]        [로봇 오른팔]                     │  보조 버튼,         │
│        [로봇 왼손 RH56F1]                    [로봇 오른손 RH56F1]              │  로그 끝 10줄)      │
│ 녹화:  [녹화]                                                                  │                     │
└ 실행 중 칩들 ...                                       Space 대상 [▼]  [모두 정지 (안전 자세)] ┘
```

### 위쪽 배지

| 배지 | 뜻 |
|---|---|
| FAKE / 실기 | 모드. 실행 중인 단위가 있으면 바꿀 수 없다. 실기로 바꿀 때 확인을 받는다 |
| 연결됨 / 콘솔 서버 끊김 | 창과 서버 사이 연결 |
| CAN UP / DOWN | can0(오른팔)·can1(왼팔)이 모두 UP 이고 FD 인가 |
| s2r CAN 점유 / 비어 있음 | sim2real 쪽 팔 제어(`ros2_control_node`, `openarm.bimanual`)가 CAN 을 잡고 있는가. 빨간색이면 팔을 시작할 수 없다 |
| RT n | 실시간 우선순위 한도. 팔 제어 스레드에 필요하다 |
| 손 드라이버 · 도메인 126 n/2 | ROS 도메인 126 에 RH56F1 각도(`/hand_<side>/angle_actual`)를 내는 손이 몇 개인가 |
| 파일럿 입력칸 | 장갑 보정 파일 주인 이름. 지금 방식(`direct`)에서는 쓰지 않는다 |

### 카드와 오른쪽 패널

카드마다 큰 버튼이 하나 있다. 나머지 기능(로그, 보정, 화면 전환, 강제 종료 등)은 카드를 눌렀을 때 오른쪽 패널에 나온다.

| 패널 | 보여 주는 것과 보조 버튼 |
|---|---|
| 머리 | adb 연결, 헤드셋 깸, 자세 입력 종류, 영상 서버, 받은 자세 수. [VR 다시 시작] [페이지 다시 열기] [영상 끊기] [HandUMI 앱 모드] [헤드셋 벗고 쓰기] [근접 센서 원래대로] [Wi-Fi 로 전환] [방향 확인] |
| 목 | pan·tilt(home 기준), 움직임 범위, 헤드셋 추적, 포트 사용자 |
| 장갑 | SenseCom, BLE 연결, 토픽, 보정 상태, 드라이버 PID, [장갑 보정 다시] [드라이버 정지] |
| 팔 | CAN, s2r 점유, TCP 보정, RT 한도, 이동 배율 입력 |
| 손 | ROS 도메인, 드라이버 위치, `angle_set` 발행자, 상태, 장갑 데이터 나이, [드라이버 끄기] |
| 녹화 | 작업 설명, 에피소드 수, 혼자 녹화 길이, 녹화 점검표 |

### 아래쪽 막대

- **실행 중 칩**: 지금 도는 단위. 누르면 그 단위의 로그 서랍이 열린다. 서랍은 최근 400 줄을 1 초마다 보여 준다. 글자와 Enter 를 보낼 수 있고 [강제 종료]도 있다.
- **Space 대상**: 창에서 Space 키를 누르면 이 단위로 간다. 없음, 팔 전체, 오른팔, 왼팔, 목, 녹화 중에서 고른다. 기본값은 마지막으로 시작한 단위다 (`core.py:358-359`). 입력칸에 커서가 있으면 Space 는 보내지 않는다.
- **모두 정지 (안전 자세)**: 아래 [정지 계열](#정지-계열) 참고.

---

## 실기 녹화 표준 순서

양팔과 양손으로 시연을 녹화하는 기본 순서다. 로봇이 움직이는 단계는 콘솔이 정확한 명령을 보여 주고 [실기 실행]을 눌러야 시작한다.

### 0. 시작 전 확인 (콘솔 밖)

콘솔은 장치를 켜거나 sudo 가 필요한 설정을 하지 않는다. 아래는 콘솔을 띄우기 전에 사람이 확인하거나 터미널에서 해 둘 일이다. 순서대로 하면 된다.

| # | 확인 | 한 줄 확인 방법 |
|---|---|---|
| 0-1 | s2r 쪽이 팔·손·목을 놓았다 | `pgrep -af "[r]os2_control_node\|[o]penarm.bimanual\|[r]h56f1_ecat_node\|[h]ead_joint_publisher"` 결과가 없다 |
| 0-2 | 팔이 rest(받침)에 있고 모터 전원이 켜져 있다 | 눈으로 확인 |
| 0-3 | CAN 두 개가 FD 1 M / 5 M 로 올라와 있다 | `ip -details link show can0` (can1 도) |
| 0-4 | 목 U2D2 가 USB 에 잡혔다 | `ls /dev/serial/by-id/ \| grep FT763P8T` |
| 0-5 | 손목 D405 두 대가 잡혔고 아무도 쓰지 않는다 | `lsusb \| grep -c 8086:0b5b` 가 2, `fuser` 결과 없음 |
| 0-6 | Quest 3 가 USB 로 연결되고 허용됐다 | `adb devices -l` 에 `Quest_3` 와 `device` |
| 0-7 | 장갑 두 개가 켜져 있고 블루투스 동글이 있다 | `bluetoothctl list` 에 컨트롤러 한 줄 |
| 0-8 | GPU 에 여유가 있다 | `nvidia-smi` |

#### 0-1. s2r 쪽 정리

이 PC 에는 sim2real 콘솔(s2r, `http://127.0.0.1:8091`)도 돈다. s2r 이 팔 bringup, RH56F1 손 드라이버, 목 노드를 띄워 두면 macq 콘솔과 같은 장치를 두고 부딪친다.

- 팔: s2r 의 `ros2_control_node`(openarm bringup)가 CAN 을 잡고 있으면 macq 콘솔 배지가 빨간 `s2r CAN 점유` 가 되고 팔이 시작되지 않는다.
- 손: s2r 손 드라이버는 떠 있어도 괜찮다(macq 콘솔이 그대로 쓴다). 다만 s2r 의 pd 노드가 `/hand_<side>/angle_set` 을 발행하고 있으면 손이 시작되지 않는다.
- 목: s2r 목 노드가 U2D2 포트를 열고 있으면 목이 시작되지 않는다. 시리얼 포트는 한 프로세스만 열 수 있다.

내리는 순서는 s2r 콘솔 창에서 단위를 끄는 순서와 같다.

1. pd (양팔)
2. 손 상태 노드
3. 손 드라이버 (macq 콘솔에서 새로 띄우게 하려면)
4. 팔 bringup
5. 목 노드

팔 bringup 을 내리면 팔 모터 토크가 전부 풀린다. 팔이 rest(받침)에 있는지 먼저 본다. 손 드라이버를 내리면 손가락은 마지막 자세에서 멈춘다. s2r 쪽 노드는 남의 작업일 수 있으니 그 세션을 쓰는 사람에게 먼저 묻는다.

#### 0-2. 팔 자세와 전원

- 양팔이 rest(아래로 늘어진 받침 자세)에 있는지 눈으로 본다. 콘솔은 시작할 때 rest 에서 크게 벗어난 팔을 거부한다. 조금 벗어난 팔은 0.05 rad/s 로 천천히 rest 에 맞춘 뒤 경로를 돈다.
- 팔 모터 전원(물리 스위치)이 켜져 있어야 한다. 전원이 꺼져 있으면 CAN 은 UP 이어도 모터가 응답하지 않는다.
- 팔 주변에 사람과 물건이 없는지 본다. rest → home 경로는 어깨를 먼저 벌린다.

#### 0-3. CAN 올리기

팔은 CAN-FD 로 움직인다. 오른팔이 `can0`, 왼팔이 `can1` 이고 둘 다 bitrate 1 M, data bitrate 5 M 에 FD 를 켜야 한다. arm4090 설정은 `auto_repair: false` 라 macq 콘솔과 녹화기는 CAN 을 검사만 하고 직접 올리지 않는다 (`configs/stations/arm4090.yaml`).

**확인**

```bash
ip -details link show can0
ip -details link show can1
```

다음이 모두 보이면 된다.

- 첫 줄에 `UP,LOWER_UP`
- `can <FD> state ERROR-ACTIVE`
- `bitrate 1000000` 과 `dbitrate 5000000`

`state BUS-OFF` 이거나 `DOWN` 이면 아래처럼 다시 올린다. `restart-ms 0` 이라 BUS-OFF 는 스스로 돌아오지 않는다.

**올리기 방법 A: s2r 스크립트 (비밀번호 없이)**

```bash
python3 ~/rl_ws/sim2real/scripts/setup/can_up.py can0 can1            # 바꿀 것만 보여 준다
python3 ~/rl_ws/sim2real/scripts/setup/can_up.py can0 can1 --execute  # 필요한 링크만 다시 올린다
```

이미 맞게 올라와 있는 링크는 건드리지 않는다. `/etc/sudoers.d/s2r-can` 이 이 세 줄의 `ip` 명령만 비밀번호 없이 허용한다(이 PC 에 설치되어 있다).

**올리기 방법 B: 직접 (sudo 비밀번호 필요)**

```bash
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000 dbitrate 5000000 fd on
sudo ip link set can0 up

sudo ip link set can1 down
sudo ip link set can1 type can bitrate 1000000 dbitrate 5000000 fd on
sudo ip link set can1 up
```

팔 프로그램이나 s2r bringup 이 CAN 을 쓰는 중에는 링크를 내리지 않는다. 내리는 순간 팔 통신이 끊긴다. 콘솔 배지가 `CAN UP` 과 `s2r CAN 비어 있음` 이면 준비가 끝났다.

#### 0-4. 목 U2D2

목 모터 두 개(pan ID 1, tilt ID 2, 1 Mbps)는 U2D2(FTDI `FT763P8T`)로 PC 에 붙는다.

```bash
ls -l /dev/serial/by-id/ | grep FT763P8T      # ../../ttyUSBn 으로 이어져 있으면 된다
fuser /dev/serial/by-id/*FT763P8T*            # 아무것도 나오지 않아야 한다
```

- 목록에 없으면 케이블이 빠졌거나 USB 허브 포트가 인식하지 못한 것이다. `journalctl -k | grep -E "FT763\|Cannot enable"` 에 "Cannot enable. Maybe the USB cable is bad?" 가 보이면 다시 꽂거나 다른 포트·케이블을 쓴다.
- `ttyUSB0`, `ttyUSB1` 같은 번호는 꽂는 순서에 따라 바뀐다. 설정은 by-id 경로만 쓴다.
- 목 모터 전원(5 V 근처)도 켜져 있어야 한다.

#### 0-5. 손목 D405

```bash
lsusb | grep 8086:0b5b                                   # 두 줄
fuser /dev/v4l/by-id/*RealSense*video-index4             # 아무것도 나오지 않아야 한다
```

- 녹화기는 `video-index4`(컬러 YUYV)를 연다. 오른쪽 `255323073425`, 왼쪽 `254723073430` 이다. 장치 이름이 USB 시리얼이라 RealSense Viewer 가 보여 주는 시리얼과 다르다.
- RealSense Viewer 나 미리보기 창이 카메라를 잡고 있으면 녹화기가 카메라를 열지 못한다. 창을 닫고 시작한다.
- 펌웨어 업데이트 알림이 떠도 누르지 않는다(두 대 펌웨어가 5.17 과 5.15 로 다르지만 지금은 그대로 쓴다).

#### 0-6. Quest 3

```bash
adb devices -l               # 2G0YC5ZH3F01LM  device ... model:Quest_3
scripts/quest_usb.sh status  # 연결 방식(USB/Wi-Fi), HandUMI 앱 설치, forward 상태
```

- Quest 를 USB-C 선으로 PC 에 꽂고 켠다. 개발자 모드가 켜져 있어야 한다.
- `unauthorized` 로 나오면 헤드셋을 쓰고 "USB 디버깅 허용"을 누른다(이 PC 를 항상 허용으로 체크).
- Quest Link 는 켜지 않는다.
- 컨트롤러 두 개도 켜 둔다. 녹화는 두 컨트롤러가 모두 추적될 때만 Space 를 받는다.

#### 0-7. 장갑 (Nova 2)

- 두 장갑의 전원을 켠다(LED 확인).
- PC 블루투스 동글이 꽂혀 있어야 한다. `bluetoothctl list` 가 비어 있으면 장갑 연결이 아무 오류 없이 실패한다.
- 장갑은 한 번에 한 PC 에만 붙는다. 다른 PC 에서 SenseCom 이 켜져 있으면 먼저 끈다.
- 실제 연결은 콘솔의 장갑 [연결]이 한다.

#### 0-8. GPU

```bash
nvidia-smi
```

녹화기는 영상을 NVENC(h264_nvenc)로 인코딩한다. 다른 학습이 GPU 를 꽉 쓰고 있어도 대개 동작한다. 다만 인코더가 막히면 녹화가 늦어질 수 있다. 다른 세션의 작업은 내리지 않고 그 세션에 먼저 묻는다.

#### 한 번에 확인

```bash
# [r] 처럼 첫 글자를 대괄호로 감싸야 이 명령 자신이 걸리지 않는다
pgrep -af "[r]os2_control_node|[o]penarm.bimanual|[r]h56f1_ecat_node|[h]ead_joint_publisher" || echo "s2r: 비어 있음"
for c in can0 can1; do ip -details link show $c | grep -qE "<FD> state ERROR-ACTIVE" && echo "$c: FD OK" || echo "$c: 다시 올릴 것"; done
ls /dev/serial/by-id/ 2>/dev/null | grep -q FT763P8T && echo "목 U2D2: OK" || echo "목 U2D2: 없음"
echo "D405: $(lsusb | grep -c 8086:0b5b) 대"
adb devices -l | grep -q "model:Quest_3" && echo "Quest: OK" || echo "Quest: 없음"
bluetoothctl list | grep -q Controller && echo "블루투스: OK" || echo "블루투스: 동글 없음"
```

### 1. 콘솔 띄우기

```bash
MACQ_STATION=arm4090 .venv/bin/macq console --real
```

### 2. 머리(Quest) [연결] → [시작]

1. [연결]: 영상 서버 `quest-view` 를 띄우고 헤드셋에 페이지를 연다. "헤드셋에 페이지가 열렸다: 헤드셋을 쓰고 [시작]" 이 나오면 된다.
2. 헤드셋을 쓰고 [시작]: PC 가 헤드셋을 VR 로 들여보낸다. 헤드셋에 카메라 영상이 보인다.
3. 처음 한 번은 오른쪽 패널에서 방향 확인을 한다. 컨트롤러를 앞·왼쪽·위로 움직여 창에 같은 축이 나오면 [방향 맞음: 팔 허용]을 누른다. 확인 시각이 저장되므로 다음부터는 하지 않아도 된다.
4. 로봇 정면을 보고 1 초 가만히 있다가 [정면 맞추기]를 누른다. 여기서 양팔의 앞 방향과 목의 기준이 정해진다. VR 을 다시 시작하거나 Quest 가 recenter 되면 정면이 풀린다. 그러면 콘솔이 "정면이 풀렸습니다"라고 말해 준다.

### 3. 장갑 [연결]

왼손이나 오른손 장갑 카드의 [연결]을 누르면 SenseCom, 두 장갑의 블루투스 연결, 장갑 드라이버까지 한 번에 켠다. "장갑 연결 + 드라이버 실행" 이 나오면 된다. 손가락 값이 이상하면 장갑 패널의 [장갑 보정 다시]를 누르고 음성 안내대로 손가락을 쥐었다 편다.

### 4. 목 [시작]

목이 home 으로 가서 잠긴다. Space 로 헤드셋 방향을 따라가기 시작하고 다시 Space 로 잠근다. [거울: 켬]은 로봇과 마주 보고 작업할 때 좌우를 뒤집는다(목을 다시 시작해야 적용).

### 5. 녹화

두 가지 방법이 있다.

**A. 사람이 직접 진행** — [녹화 시작]

1. 녹화 패널에서 작업 설명(`task`)과 에피소드 수를 정한다.
2. [녹화 시작] → [실기 실행]. 콘솔이 필요한 손 드라이버, 손 노드, 녹화기를 한 번의 승인으로 차례로 켠다.
3. 팔이 손을 주먹으로 쥐고 rest → home 경로를 돈 뒤 손을 편다. 녹화 카드가 "에피소드 준비: Space 로 시작" 이 되면 준비 끝이다.
4. 양손 컨트롤러가 헤드셋에 보이는 상태에서 Space → 녹화 시작, 다시 Space → 저장(시작 1 초 뒤부터). R 은 이번 시도를 버리고 home 으로, Q 는 세션을 끝낸다.
5. 저장하면 팔이 home 으로 돌아가 다음 에피소드를 기다린다.

**B. 혼자 녹화** — [혼자 녹화 (N 초)]

조작자가 혼자 헤드셋을 쓰고 진행할 때 쓴다. 콘솔이 목·손·녹화기를 켜고 카운트다운, 정면 저장, 녹화, 저장, home 복귀를 음성으로 안내하며 진행한다. 자세한 순서는 [혼자 녹화](#혼자-녹화)를 본다.

### 6. 끝내기

1. 녹화 카드 [정지] 또는 Q: 팔이 home → rest 로 가고 손이 주먹을 쥔다.
2. [모두 정지]로 남은 것을 내린다. 손 노드와 손 드라이버는 팔이 rest 에 도착한 뒤에 내려간다.
3. [콘솔 종료]: 장갑 드라이버와 SenseCom 까지 정리한다.
4. 녹화 데이터를 학습에 넣기 전에 검진 도구를 돌린다.

```bash
.venv/bin/macq check-data --last          # 마지막 세션
.venv/bin/macq check-data --date 20261117 # 그날 세션 전부
```

---

## 카드별 기능

### 머리 (Meta Quest 3)

| 버튼 | 하는 일 | 실행 명령 |
|---|---|---|
| [연결] | 영상 서버를 띄우고 헤드셋에 페이지를 연다(VR 진입은 안 함) | `macq quest-view --view <pip\|camera\|passthrough>` 후 `scripts/quest_usb.sh page` |
| [시작] | PC 에서 헤드셋을 VR 로 들여보낸다 | `scripts/quest_usb.sh vr` |
| [정면 맞추기] | 지금 헤드셋 방향을 로봇 정면으로 저장 | quest-view 의 `POST /front` |
| [화면: …] | 헤드셋 화면을 pip → camera → passthrough 순으로 바꾼다. 영상 서버가 돌면 재시작 없이 바뀐다 | quest-view 의 `POST /view` |
| [안 쓰고 시작] | 헤드셋을 쓰지 않고 컨트롤러만 쥘 때. 근접 센서를 끄고 깨운 뒤 연결과 시작을 한다. 헤드셋은 로봇 정면 쪽을 보게 둔다 | `quest_usb.sh unworn` → 연결 → 시작 |
| [근접 센서 원래대로] | 위를 되돌린다 | `quest_usb.sh worn` |
| [HandUMI 앱 모드] | 영상 없이 HandUMI 앱의 자세만 받는 예전 방식 | `quest_usb.sh app` |
| [Wi-Fi 로 전환] | 선을 꽂은 채 누르면 이후 선을 빼도 된다. 지연이 늘고 끊기면 팔이 멈춘다. USB 권장 | `quest_usb.sh wifi` / `wifi-off` |

자세 입력 종류는 네 가지다 (`gates.py:29-38`).

| 종류 | 언제 |
|---|---|
| `view` | 실기에서 quest-view 가 돌 때(지금 기본) |
| `app` | HandUMI 앱 모드(adb forward) |
| `mock` | fake 모드의 가짜 Quest |
| `external` | 콘솔 밖 프로그램이 TCP 65432 를 쓰는 중. 이때는 팔·녹화를 막는다 |

### 목 (Dynamixel XC330 × 2)

- [시작]: `macq head --backend real --unlock key ...` 를 띄운다. 목은 home 에 잠긴 채 시작한다.
- Space: 잠금을 풀고 헤드셋 방향을 따라간다. 다시 Space 를 누르면 home 으로 가서 잠긴다.
- [정지]: home 으로 돌아간 뒤 끝난다.
- 포트는 `/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT763P8T-if00-port0` 이다. 포트가 없거나 다른 프로그램(s2r 목 노드)이 잡고 있으면 시작이 막힌다.

### 장갑 (SenseGlove Nova 2)

| 버튼 | 하는 일 |
|---|---|
| [연결] | `nova2.sh up both`(SenseCom, BLE 연결) → 장갑 드라이버(`nova2.sh driver`) → 두 손 토픽 확인. 드라이버가 떠 있는데 한쪽 데이터가 없으면 드라이버를 다시 띄운다 (`core.py:851-872`) |
| [장갑 보정 다시] | SDK 보정을 처음부터 다시 한다. 로봇 손은 그동안 [홈]이나 [주먹]으로 둔다 |
| [드라이버 정지] | 장갑 드라이버만 내린다. 로봇 손 노드가 돌면 거부한다(장갑이 멈추면 손도 그 자리에서 멈추기 때문) |

- 장갑 드라이버와 SenseCom 에는 콘솔의 [모두 정지]가 닿지 않는다(`setsid` 로 따로 뜸). [콘솔 종료] 때만 정리된다.
- 장갑은 한 번에 한 PC 에만 붙는다. 다른 PC 의 SenseCom 을 먼저 닫는다.
- 지금 손 제어 방식은 `direct`(SDK 값으로 손을 움직임)이며 보정은 SDK 보정 하나뿐이다. 패널 안 접힌 "이전 방식 보정"은 `configs/hands/nova2_to_rh56f1.yaml` 의 `method` 를 바꿨을 때만 쓴다.
- bash ~/bumsu/motion_acq/scripts/nova2.sh down 연결이 잘 안될 때 이 명령어로 강제 종료후 다시 시도

### 로봇 팔 (OpenArm, 오른팔 can0 · 왼팔 can1)

한 팔씩 쓸 때는 팔 카드, 두 팔과 두 손을 함께 쓸 때는 가운데 [전체 시작]을 쓴다.

| 버튼 | 한 팔 카드 | 전체 시작(양팔+양손) |
|---|---|---|
| 첫 버튼 | [홈]: rest → home 경로를 돌고 Space 를 기다린다 | [전체 시작]: 손 드라이버 → 손 노드 → 손 명령 → 팔, 한 번의 승인 |
| Space | [따라가기]: 컨트롤러를 따라간다 | [전체 따라가기] |
| H | [홈]: 따라가던 팔이 home 으로 돌아가 Space 를 기다린다 | [전체 홈] |
| SIGINT | [정지]: home → rest 로 간 뒤 모터를 끈다 | [정지 (home → 차렷)] |

- 실행 명령: `macq teleop-real --device meta --robot openarm_rh56f1 --side <right|left|both> --translation-scale <배율> --skip-feetech --space-start ...` (`units.py:237-271`).
- 팔이 rest 에서 벗어나 있으면 먼저 0.05 rad/s 로 rest 에 맞춘 뒤 경로를 돈다.
- **손과의 연동(hand_link)**: 팔은 경로를 돌기 전에 손에게 주먹을 쥐라고 하고 home 에 도착하면 손을 편다. 정지할 때도 주먹을 쥔 뒤 rest 로 간다. 손이 15 초 안에 주먹을 쥐지 못하면 팔은 경로를 거부하고 home 에서 버틴다.
- 한 팔만 시작하면 그 팔의 손은 주먹으로 쥔 채 있다. 손을 펴려면 손 카드의 [홈]이나 [따라가기]를 쓴다.
- 오른팔과 왼팔은 동시에 따로 돌 수 있다. [전체 시작]이나 녹화가 돌 때는 한 팔 버튼이 꺼진다.
- **경로 도중 실패**: 팔은 그 자리에서 버티고 빨간 막대에 [다시 홈] [차렷] [모터 끄기]가 뜬다. [모터 끄기]는 팔을 받쳤는지 한 번 더 묻는다.
- Space(따라가기)는 Quest 자세가 있어야 한다. [홈]과 [차렷]은 Quest 없이도 된다.

### 로봇 손 (Inspire RH56F1, EtherCAT)

| 버튼 | 하는 일 |
|---|---|
| [홈] | 드라이버와 노드가 없으면 같이 띄우고, 손을 편 채 멈춘다. 장갑은 무시한다 |
| [따라가기] | 1 초 동안 기준 자세(엄지·검지 C 자)를 잡은 뒤 장갑을 따라간다. 장갑 토픽이 있어야 한다 |
| [주먹] | 주먹을 쥐고 멈춘다. 노드는 그대로 둔다 |
| [끄기] | 주먹을 쥔 뒤 노드가 끝난다. 드라이버는 남는다 |
| [드라이버 끄기] (패널) | 노드가 꺼진 뒤에만 된다. 드라이버는 EtherCAT 을 INIT 으로 돌리며 끝난다 |

- 손 노드: `ros2 run motion_acq_hand hand_node --ros-args -p side:=<side> ...` (ROS 도메인 126).
- 손 드라이버: s2r 의 `rh56f1_driver.py --side <side>`. 실기에서 드라이버가 없으면 콘솔이 직접 띄운다(`ecat_<side>`). s2r 이 이미 띄웠으면 그것을 그대로 쓴다 (`units.py:356-377`, `gates.py:141-154`).
- [홈]과 [따라가기]는 걸려 있던 FAULT 도 풀고 다시 켠다.
- 카드 상태 문구: "home(펼침)으로 이동", "기준 자세… 1초 멈춤", "장갑 따라가는 중", "주먹 (팔이 경로를 도는 중)", "장갑 데이터 없음: 손이 멈춰 있다 (장갑 [연결] 다시)".

### 녹화

[녹화 시작]이 만드는 명령 (`core.py:188-196`, `units.py:284-303`):

```bash
macq teleop-record --device meta --robot openarm_rh56f1 --side <arm_side> \
  --translation-scale <배율> --skip-feetech --space-start --no-rerun \
  --controller-tcp-calibration configs/calibration/controller_tcp/identity.yaml \
  --task "<작업 설명>" --num-episodes <N> \
  --output-dir outputs/arm4090_<YYYYmmdd_HHMMSS> \
  --cameras head,right_wrist,left_wrist \
  --sidecar head=47101 --sidecar hand_right=47111 --sidecar hand_left=47112
```

**함께 기록되는 것**

| 항목 | 들어가는 조건 |
|---|---|
| 양팔 관절·명령 | 항상 |
| Quest 자세(컨트롤러, 헤드셋) | 항상 |
| 목 상태 (`--sidecar head`) | 목 단위가 돌 때 |
| 손 상태·장갑 각도 (`--sidecar hand_<side>`) | 그 손 노드가 돌 때 |
| 머리 카메라 `head` (848×480, 30 fps) | quest-view 가 돌 때 |
| 손목 카메라 `right_wrist`, `left_wrist` (D405 컬러 640×480, 30 fps) | 실기 모드일 때 항상 |

돌고 있지 않은 스트림은 빼고 녹화한다. 시작 확인창에 "빠진 것: …" 으로 알려 준다. 하나도 없으면 `--no-sidecars` 로 팔만 기록한다.

**녹화 점검표** (녹화 패널, `core.py:940-958`): Quest 자세, 로봇 팔(한 팔 단위가 꺼져 있어야 함), 카메라 영상(quest-view), 목, 로봇 오른손, 로봇 왼손. 손목 D405 상태는 이 표에 없다.

**키**

| 키 | 녹화 중 동작 |
|---|---|
| Space | 준비 상태에서 에피소드 시작, 녹화 중이면 저장(시작 1 초 뒤부터) |
| R | 이번 시도를 버리고 home 으로 |
| Q | 이번 시도를 버리고 세션 끝 |

녹화 카드의 단계 문구: "Quest 트래킹 연결 중" → "저장 경로로 이동 중" → "컨트롤러 트래킹 기다림" → "에피소드 준비: Space 로 시작" → "녹화 중: Space 로 저장" → "저장 중" → "저장됨: home 으로 복귀".

### 혼자 녹화

[혼자 녹화 (N 초)] 한 번으로 아래를 차례로 진행한다 (`console/solo.py`, `core.py:670-778`).

1. 목, 손 드라이버, 손 노드, 녹화기(양팔)를 한 번의 승인으로 켠다.
2. 목이 home 에 잠길 때까지 최대 60 초, 녹화가 "에피소드 준비"가 될 때까지 최대 240 초 기다린다. 컨트롤러가 안 보이면 15 초마다 "컨트롤러가 보이지 않습니다…"라고 말한다.
3. 10 초 카운트다운. 마지막 5 초는 로봇 정면을 보고 가만히 있는다.
4. 0 초에 정면을 저장한다. 실패하면 5 초 뒤 다시, 최대 3 번.
5. 목 잠금을 풀고 녹화를 시작한다. 목·양팔·양손이 함께 따라간다.
6. N 초(`solo_s`, 기본 60) 뒤 저장하고 목과 팔이 home 으로 돌아간다.

- 중간에 [중지 (저장하고 홈)]를 누르면 거기까지 저장하고 home 으로 간다.
- 혼자 녹화 중에는 창에서 녹화·목으로 가는 Space 를 막는다. 실수로 누른 Space 가 녹화를 일찍 저장한 일이 있어서다.
- 시작 조건: Quest 자세가 있고 방향 확인을 마쳤으며 한 팔 단위·전체 시작이 꺼져 있어야 한다. 목이 따라가는 중이면 "목이 따라가는 중입니다: 목을 잠그고(home) 다시" 로 멈춘다.

---

## 실기 확인과 시작 걸림돌

### 실기 확인

로봇이 움직이는 단위(팔, 목, 녹화, 손 명령, 손 드라이버)는 실기 모드에서 두 번에 걸쳐 시작한다 (`core.py:319-347`).

1. 버튼을 누르면 콘솔이 실행할 정확한 명령을 보여 준다.
2. [실기 실행]을 누르면 보여 준 그 명령을 그대로 실행한다.

명령이 바뀌었거나 120 초가 지나면 다시 묻는다. fake 모드에서는 묻지 않는다. Quest 연결, 장갑 연결, 손 노드(꺼진 채 뜸)도 로봇을 움직이지 않아 확인을 건너뛴다.

### 시작 걸림돌

시작 전에 콘솔이 검사해서 막는 경우와 그때 나오는 문구다 (`console/gates.py`).

| 대상 | 문구(요약) | 할 일 |
|---|---|---|
| 모두 | "콘솔이 종료 중이다" | 기다린다 |
| 모두 | "이전 콘솔이 남긴 … 가 아직 돈다" | 빨간 막대에서 [정지] |
| 팔·녹화 | "{다른 단위} 실행 중" | `arm`·`record` 는 서로도, 한 팔 단위와도 함께 돌 수 없다 |
| 팔 | "CAN … 가 UP/FD 가 아님" | s2r 콘솔 CAN 단계 또는 운영자가 CAN 을 올린다 |
| 팔 | "s2r 가 CAN 을 잡고 있다" | s2r 콘솔에서 팔 bringup 을 끈다 |
| 팔 | "장갑 보정 중: 끝난 뒤 팔 시작" | 보정을 끝낸다 |
| 녹화·따라가기 | "Quest 자세 입력 없음" | 머리 [연결]·[시작] |
| 녹화·따라가기 | "…방향 확인을 마칠 것" | 머리 패널 방향 확인 |
| 녹화·따라가기 | "정면 미설정" | [정면 맞추기] |
| 녹화·따라가기 | "TCP 65432 를 이 콘솔 밖의 … 가 쓰는 중" | 그 프로그램을 끈다 |
| 목 | "머리 포트 없음" | U2D2 USB 케이블을 다시 꽂는다 |
| 목 | "머리 포트를 PID … 가 사용 중" | s2r 목 노드를 끈다 |
| 손 | "…EtherCAT 드라이버가 도메인 126 에 없다" | 드라이버를 켠다 |
| 손 | "/hand_<side>/angle_set 을 다른 노드가 발행 중(s2r pd?)" | s2r pd 를 끈다 |
| 손 | "장갑 토픽 없음" | 장갑 [연결] |
| 실기 전체 | "장치 상태를 아직 못 읽었다(또는 오래됨)" | 몇 초 뒤 다시 |

---

## 정지 계열

| 동작 | 신호 | 결과 |
|---|---|---|
| 카드 [정지] | SIGINT 한 번 | 프로그램이 안전 자세(목 home, 팔 home → rest, 손 주먹)로 간 뒤 끝난다. 두 번째 [정지]는 "이미 정지 중"으로 거부한다. 두 번째 SIGINT 가 안전 자세 복귀를 끊기 때문이다 |
| [모두 정지 (안전 자세)] | SIGINT 차례로 | ① 팔·목·Quest·녹화 등 손 이외 전부 → ② 팔이 끝날 때까지(최대 180 초) 기다린 뒤 손 노드 → ③ 최대 30 초 뒤 손 드라이버 |
| [강제 종료] (로그 서랍) | SIGTERM, 5 초 뒤 SIGKILL | 안전 자세 복귀가 없다. 팔이면 받친 뒤에만 쓴다 |
| [콘솔 종료] | 모두 정지 + 장갑 정리 | 위 [끄기](#끄기) 참고 |

- 팔 카드 [정지]는 그 팔의 손 노드가 꺼져 있으면 거부한다. rest 경로는 손이 주먹이라고 가정하고 만들었다. 손 카드 [주먹]을 먼저 누르거나 [모두 정지]를 쓴다.
- 손은 팔이 rest 에 도착한 뒤에 내린다. 저장된 경로가 손 모양을 가정하기 때문이다.

---

## fake 모드

실물을 건드리지 않고 화면과 흐름을 연습하거나 코드를 시험할 때 쓴다.

| 되는 것 | 안 되는 것 |
|---|---|
| 가짜 Quest(`mock_quest`)와 테스트 패턴 영상 | 장갑 [연결], 장갑 보정 |
| 목 `--backend fake`, 팔 `--fake-robot` | 손 드라이버 단독 시작(가짜 손 launch 가 같이 띄움) |
| 가짜 손 `fake_hand.launch.py`(ROS 도메인 177, localhost 전용) | [정면 맞추기], [안 쓰고 시작], [시작] |
| 방향 확인 | 손목 D405 녹화 |
| 승인 없이 바로 시작 | 실행 중인 단위가 있을 때 모드 전환 |

가짜 손은 fake 보정 파일이 있어야 뜬다. 없으면 `scripts/fake_hand_check.sh <side>` 를 한 번 돌린다.

---

## 설정 항목

설정은 `logs/console/settings.json` 에 저장되고 다음에 콘솔을 띄울 때 그대로 쓴다 (`core.py:34-38, 137-157`).

| 키 | 기본값 | 범위 | 뜻 |
|---|---|---|---|
| `arm_side` | right | right, left, both | 전체 시작과 녹화가 움직이는 팔. 혼자 녹화는 both 로 바꾼다 |
| `scale` | 0.5 | 0.1 ~ 1.7 | 컨트롤러 이동 대비 로봇 손끝 이동 배율 |
| `task` | teleop demonstration | 200 자 | 녹화 작업 설명. 데이터셋에 들어간다 |
| `episodes` | 10 | 1 ~ 500 | 세션당 에피소드 수 |
| `solo_s` | 60 | 5 ~ 600 초 | 혼자 녹화 길이 |
| `headset_view` | pip | pip, camera, passthrough | 헤드셋 화면 |
| `head_mirror` | 끔 | | 목 좌우 거울. 목을 다시 시작해야 적용 |
| `webxr_arm_ok` | 빈 값 | | 방향 확인을 마친 시각. 비어 있으면 헤드셋 영상 입력으로 팔을 움직일 수 없다 |
| `user` | 빈 값 | 영숫자, `-`, `_` | 장갑 보정 파일 주인. `direct` 방식에서는 쓰지 않는다 |

---

## 로그와 파일

| 위치 | 내용 |
|---|---|
| `logs/console/<YYYYmmdd_HHMMSS>/<단위>_<시각>.log` | 단위별 출력. 첫 줄은 실행한 명령, 끝 줄은 종료 코드 |
| `logs/console/intents.jsonl` | 운영자 조작 기록(시작, 정지, 키, job, 모드, 모두 정지, 종료) |
| `logs/console/running.json` | 지금 콘솔이 띄운 프로세스 |
| `logs/console/settings.json` | 설정 |
| `logs/console/launcher.log`, `chrome.log` | 메뉴로 띄웠을 때의 출력, 창 출력 |
| `logs/nova2/` | 장갑 드라이버·SenseCom 로그 |
| `outputs/arm4090_<시각>/` | 녹화 데이터셋(LeRobot v3). `logs/teleop_record.log` 에 타이밍 진단이 남는다 |

`outputs` 는 원본 `~/rl_ws/motion_acq/outputs` 를 가리키는 심볼릭 링크다. 두 사본의 녹화가 같은 곳에 쌓인다.

---

## 문제 해결

### Space 를 눌러도 녹화가 시작되지 않는다

녹화기는 **두 컨트롤러가 모두 추적되는 동안에만** Space 를 받는다. 추적이 안 되는 동안 들어온 Space 는 로그도 남기지 않고 버린다 (`src/motion_acq/scripts/teleop_record.py:1346-1389`).

- 녹화 카드가 "컨트롤러 트래킹 기다림"이면 컨트롤러가 안 보이는 상태다.
- 두 컨트롤러를 깨우고(버튼 누르기, 배터리 확인) 헤드셋 카메라에 보이게 든 뒤 다시 누른다.
- 아래 막대의 Space 대상이 "녹화"인지 본다. 입력칸에 커서가 있으면 Space 가 가지 않는다.
- 저장 Space 는 녹화 시작 1 초 뒤부터 받는다.

### 팔이 시작되지 않는다: "s2r 가 CAN 을 잡고 있다"

sim2real 콘솔(127.0.0.1:8091)이 팔 bringup 을 띄워 둔 상태다. s2r 콘솔에서 pd → 손 상태 노드 → 손 드라이버 → 팔 bringup 순으로 단위를 끈다. 끄기 전에 팔이 rest(받침)에 있는지 확인한다. 팔 bringup 을 내리면 모터 토크가 풀린다.

### 목이 시작되지 않는다: "머리 포트 없음"

U2D2(FTDI `FT763P8T`)가 USB 에서 빠졌다. `journalctl -k | grep -E "usb 3-11|FT763"` 에 "Cannot enable. Maybe the USB cable is bad?" 가 보이면 케이블을 다시 꽂거나 다른 포트·케이블을 쓴다.

### 녹화 때 손목 카메라를 열지 못한다

다른 프로그램(RealSense Viewer, 미리보기 스크립트)이 D405 를 잡고 있다. 그 프로그램을 먼저 닫는다.

```bash
fuser /dev/v4l/by-id/*RealSense*video-index4
```

### 콘솔 창이 안 보인다

창이 다른 창 뒤나 다른 모니터에 떠 있을 수 있다. 같은 명령을 다시 실행하면 창이 다시 열린다. 서버가 살아 있는지는 `curl -s http://127.0.0.1:8790/api/ping` 으로 본다.

### 콘솔을 껐는데 장갑 드라이버가 남아 있다

로봇 손 노드가 남아 있으면 콘솔이 장갑을 일부러 남긴다. 이때는 직접 내린다.

```bash
scripts/nova2.sh down
```

### 손목 카메라를 켠 뒤 팔이 가끔 끊긴다

손목 D405 두 대를 녹화기 프로세스 안에서 함께 읽으면서 IK 계산이 평균 3.0 ms 에서 3.9 ms 로 늘었다. 가끔 0.2 ~ 0.35 초 동안 명령이 늦게 나간다(11.02~11.04 세션 30개와 11.16 세션 12개 비교). 데이터는 정상으로 저장되지만 조작감이 나빠진다. 줄이려면 `configs/stations/arm4090.yaml` 에서 손목 카메라 `fps` 를 15 로 낮춰 본다(아직 시험하지 않은 방법이다).

### 두 콘솔을 함께 띄울 수 없다

원본(`~/rl_ws/motion_acq`)과 사본(`~/bumsu/motion_acq`) 콘솔은 같은 포트 8790 과 같은 장치를 쓴다. 한 번에 하나만 띄운다.

---

## 두 PC 구성 (영상 PC 4090)

`configs/stations/arm4090.yaml` 에 `vision:` 절이 있으면 실기 모드에서 Quest 3, 머리 D435i, 손목 D405 두 대를 영상 PC(4090, 192.168.0.40)에서 다룬다. 콘솔과 팔·손·목·장갑·녹화기는 이 PC(5090)에 그대로 있다. 손목 카메라를 녹화기 안에서 함께 읽으면서 생긴 IK 지연(3.0 → 3.9 ms)을 없애려고 나눴다.

```
4090: Quest 3(USB) · quest-view(D435i, :8787 :65432 :42000 :47126) · record-video(D435i + D405×2)
5090: 콘솔 · 팔 · 손 · 목 · 장갑 · teleop-record(카메라 없음, --quest-ip 192.168.0.40)
```

- 콘솔은 4090 의 quest-view, `quest_usb.sh`, `record-video` 를 `ssh -tt` 로 띄운다. 코드는 4090 `~/bumsu/motion_acq_vision` 사본에서 돈다.
- [정지]는 그 pty 에 Ctrl+C 를 써서 4090 프로그램이 SIGINT 를 받게 한다. ssh 에 SIGINT 를 보내면 연결만 끊긴다.
- [녹화 시작]은 4090 `record-video` 를 먼저 켜고 녹화기를 띄운다. 녹화기가 끝나면(Q, [정지], [모두 정지], 혼자 녹화) 영상 녹화도 마지막 조각을 저장하고 끝난다.
- 영상은 4090 `outputs/<녹화 폴더 이름>_video` 에 LeRobot 형식으로 쌓인다. 300 초마다 조각을 저장하며, 저장하는 동안 약 0.25 s 가 빈다.
- fake 모드는 예전처럼 모두 이 PC 에서 돈다.
- 처음 한 번: 이 PC 에서 `ssh-copy-id user@192.168.0.40`. `check` 가 영상 PC 항목을 ssh 로 본다.

### 합치기

녹화기는 Quest 시각을 맞추려고 4090 quest-view 에 계속 ping 을 보낸다. 그래서 데이터셋 매 줄에 두 PC 의 시계 차이(`aligned_time_ns − device_time_ns`)가 남는다. `merge-video` 는 이 값으로 줄마다 가장 가까운 영상 프레임을 고른다.

```bash
rsync -a user@192.168.0.40:bumsu/motion_acq_vision/outputs/arm4090_<ts>_video outputs/
.venv/bin/macq merge-video outputs/arm4090_<ts> --video outputs/arm4090_<ts>_video   # → outputs/arm4090_<ts>_merged
.venv/bin/macq check-data outputs/arm4090_<ts>_merged
```

60 ms 안에 맞는 프레임이 없는 줄은 그 카메라 `healthy=0` 으로 남고, 개수는 끝에 출력된다. 원본 두 폴더는 바꾸지 않는다. `vision:` 절을 지우면 한 PC 구성으로 돌아간다.

## 원본과 다른 점

| 기능 | 원본 `~/rl_ws/motion_acq` | 이 사본 |
|---|---|---|
| 녹화 카메라 | quest-view 가 돌 때 머리 카메라만 | 머리 + 손목 D405 두 대(실기) |
| 콘솔 종료 | 장갑 드라이버·SenseCom 이 남는다 | `nova2.sh down` 으로 정리 |
| direct 방식 글러브 각도 | 데이터셋에 0 으로 저장 | 원각도 20 개 저장 |
| 손 노드 코드 | 원본 `ros_ws/install` | 사본 코드를 먼저 읽는다 |
| 녹화 데이터 검진 | 없음 | `macq check-data` |

`ros_ws/build`, `install`, `log`, `external` 과 `outputs` 는 원본을 가리키는 심볼릭 링크다. 원본에서 `colcon build` 를 하면 사본도 바뀐다. 자세한 비교는 `~/rl_ws/report/misc/misc_motion_acq_console_diff_1117.html` 에 있다.

---

## 소스 지도

| 파일 | 역할 |
|---|---|
| `src/motion_acq/console/launcher.py` | 진입점, 창 띄우기, 종료 순서 |
| `src/motion_acq/console/server.py` | HTTP API, 보호 장치 |
| `src/motion_acq/console/core.py` | 단위 만들기, 실기 승인, job, 설정, 상태 스냅샷 |
| `src/motion_acq/console/units.py` | 단위별 실행 명령, station 설정 해석 |
| `src/motion_acq/console/gates.py` | 시작 걸림돌, Quest 입력 종류 판별 |
| `src/motion_acq/console/supervisor.py` | 자식 프로세스, 가상 터미널, 신호, `running.json` |
| `src/motion_acq/console/probes.py` | adb·CAN·포트·장갑·ROS 상태 조사 |
| `src/motion_acq/console/solo.py` | 혼자 녹화 진행 |
| `src/motion_acq/console/direction.py` | 방향 확인 |
| `src/motion_acq/console/phases.py` | 로그에서 단계 문구 읽기 |
| `src/motion_acq/console/web/` | 창(HTML, CSS, JS) |
| `configs/stations/arm4090.yaml` | 장치 구성: CAN, 목 포트, 카메라, 손 드라이버, 녹화 포트 |
| `scripts/quest_usb.sh`, `scripts/nova2.sh` | Quest 와 장갑 보조 스크립트 |
