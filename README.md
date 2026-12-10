# motion_acq

Meta Quest -> OpenArm teleoperation and demonstration capture, run as two independent stations
(arm4090, arm5080). Derived from HandUMI (Apache-2.0); see UPSTREAM.md.

## Stations

Two independent stations, each with its own Meta Quest and OpenArm pair:

| station | PC | robot YAML | hands | rig file |
|---|---|---|---|---|
| arm4090 | RTX 4090 robot PC | `openarm_rh56f1` | RH56F1 on both arms | `configs/stations/arm4090.yaml` |
| arm5080 | RTX 5080 PC | `openarmv1` (HandUMI default) | OpenArm gripper now, LEAP hand planned (Quest-only tests) | `configs/stations/arm5080.yaml` |

`openarm_rh56f1` (arm4090) is built from the hdgp asset
`openarm_rh56f1_bi_rl` by `scripts/build_openarm_rh56f1_urdf.py`: arm joints
renamed for the OpenArm driver, hands fixed open (thumb_1 1.57 rad), head
fixed, TCP = palm sensor frame (right (0.08, -0.30, 0.45) m at home), home and
IK posture = sim2real `rh56f1_aglt`. Every link matches the hdgp model within
1e-9 m; `--check` (also a test) fails if the hdgp asset changes. Meshes are
referenced from `~/r2s/robot_descriptions` like the hdgp asset; IK does not load them.
`--robot` defaults to the station's `recording.robot`.

Select the station per shell: `export MACQ_STATION=arm4090`. Run commands from
the repository root. STEP 1 drives only J1..J7; the J8 gripper motor is disabled
by `robots.openarmv1.gripper.enabled: false` in each station file.

## Install

```bash
echo 3.14 > .python-version   # any Python >= 3.12
CMAKE_PREFIX_PATH=$HOME/opt/cli11 CMAKE_ARGS="-DCMAKE_PREFIX_PATH=$HOME/opt/cli11" \
  uv sync --extra openarm --extra sim
uv run --group dev pytest -q tests
```

`openarm_can` needs CLI11 at build time (`libcli11-dev` or a local install).

## Check without a Quest (mock sender)

The pipeline also runs against the bundled mock Quest (TCP 65432, UDP 42000 on
localhost). Stop any `adb forward` first; both use local port 65432:

```bash
export MACQ_STATION=arm4090
.venv/bin/python -m motion_acq.tracking.mock_quest_sender &      # terminal 1
macq tracking pose --device meta --quest-ip 127.0.0.1             # terminal 2
macq teleop --device meta --robot openarmv1 --quest-ip 127.0.0.1 \
  --skip-feetech --skip-cameras --auto-start --no-browser         # sim only
```

`--skip-feetech` is needed: the HandUMI handheld Feetech grippers are not used.
Without them the double-squeeze start gesture is unavailable, so start with
`--auto-start` (sim) or `--space-start` (real).

## Code flow

The main development checkout is the local 5090 PC. Commit and push there to
`kuku` (https://github.com/KUKU-Robot-Lab/motion_acq, the canonical repo);
`origin` is a personal mirror. The stations only pull:

```bash
cd ~/r2s/tel_acq && git pull   # main tracks kuku/main
```

## CAN per station

| station | right arm | left arm | auto_repair |
|---|---|---|---|
| arm4090 | can0 | can1 | false: s2r owns the links; motion_acq only validates them |
| arm5080 | can0 | can1 | true (one PCAN-USB Pro FD; VERIFY wiring with show_param) |

## Operator console: `macq console`

One window for the assistant instead of terminals, separate from the sim2real
console (its own server on 127.0.0.1:8790 and its own Chrome app window).

```bash
MACQ_STATION=arm4090 macq console --real         # real robot; --fake (default) touches nothing
MACQ_STATION=arm4090 macq console --install-desktop   # app menu entry "macq 콘솔 (arm4090)", real mode
```

The window is laid out like a body: operator gear on top (head = Quest,
neck = Dynamixel, left / right hand = Nova 2), the robot below (left / right
arm, left / right RH56F1 hand), recording at the bottom. Each part has one
main button; everything else (logs, calibration, HandUMI app mode, force
stop) is in the panel on the right when the part is clicked.

| part | main button | runs |
|---|---|---|
| 머리 (Quest) | 연결 → 시작 | quest-view (head camera + pose server) and the page in the headset, then VR from the PC: the camera shows in the headset. Fake: mock sender + test pattern |
| 목 (Dynamixel) | 시작 / Space / 정지 | `macq head --unlock key` |
| 왼손·오른손 (Nova 2) | 연결 | `nova2.sh up`, then the glove driver as soon as both are connected (needs `ros_ws_setup.sh --full`: SenseCom) |
| 로봇 오른팔·왼팔 | 홈 / 따라가기 / 홈 / 정지 | one arm alone: `macq teleop-real --side right` (unit `arm_right`) or left (`arm_left`); both may run at once. [홈] = rest -> home, [따라가기] = Space, [홈] while following = H (back home, waits for Space) |
| 전체 시작 (between the arms) | 전체 시작 / 전체 따라가기 / 전체 홈 / 정지 | both arms + both hands: `macq teleop-real --side both` (unit `arm`), hands set back to auto |
| 로봇 손 (RH56F1) | 홈 / 따라가기 / 끄기 | driver + hand_node if missing, then `/motion_acq/hand_<side>/command`: home (open, still) or follow (the glove, whatever the arm does at home); 끄기 = fist, then the node exits |
| 녹화 | 녹화 시작, then Space / R / Q | `macq teleop-record` with every running stream: arms, head, hands, gloves, the Quest poses (controllers, HMD) and the head camera video taken from quest-view (TCP 47126, camera type `quest-view`) |

The arms follow the headset view's (WebXR) controllers only after the direction
check (머리 > 방향 확인): the window shows how far each controller moved in robot
axes (forward / left / up) while the robot stays still; [방향 맞음] allows it.

- Real mode: a unit that moves the robot (arm, head, record, hand enable) shows
  its exact command and starts only after [실기 실행]. Blockers are checked
  first: CAN up/FD and not held by s2r, head port free, a Quest pose source
  (arms over the headset view only after the direction check), the
  RH56F1 EtherCAT driver present on `hands.ros_domain_id` (126) with nobody
  else publishing `/hand_<side>/angle_set`.
- 정지 sends SIGINT once (arms home -> rest, head home, hands open); a second
  stop is refused because it would cut that return short. 강제 종료 (SIGTERM,
  then SIGKILL, no safe pose) is in the log drawer and asks first. 모두 정지
  stops everything the same way.
- Keyboard Space in the window goes to the Space target in the bottom bar
  (the last started of arm / head / record). A program waiting for Enter
  (the OpenArm power-off question, calibration poses) shows a red bar with the
  button.
- Closing the window leaves the server and the robot as they are; run the
  command again to reopen it. [콘솔 종료] or Ctrl+C stops every unit safely
  first. Children are listed in `logs/console/running.json`, so a console
  started after a crash shows what is still running. Logs per unit:
  `logs/console/<time>/`, every operator action: `logs/console/intents.jsonl`.
- Arm and hands (arm4090, 10.06): the arm start closes the RH56F1 hands to the fist (rest), plays the
  stored path rest -> home, then the hands open and follow the gloves; the stop closes them again before
  the path home -> rest (`motion_acq.hand_link`, UDP `robots.openarm_rh56f1.hand_link` of the station).
  An arm start brings up the hand drivers and nodes of its sides first (disabled, one approval); at home
  the hands open and wait. All at once ([전체 시작], auto) they follow the gloves when the arms follow
  (hold the open hand still for the 1 s reference). One by one (10.11): check each arm and hand alone with
  its own [홈] / [따라가기] first; a hand's [홈] / [따라가기] overrides its arm at home or following (the
  arm's path still holds the fist) and also clears a latched FAULT. A hand [끄기] works on its own,
  arm on or off (10.11): the hand ends at the fist and the node exits; an arm's [차렷] then asks for that
  hand's [주먹] first (the rest path needs the fist confirmed by the node). 모두 정지 is never refused.
  The arms do not need the Quest (10.11): [홈] / [차렷] run without it; only [따라가기] (Space) is
  refused until the Quest poses come in (and the WebXR direction check is done), and the Quest may be
  connected while an arm waits at home (not while one follows).
  One arm's [홈] (10.11, option B) needs no glove: its hand comes up, closes ([주먹]) and stays closed at
  home; only the hand's own [홈] / [따라가기] opens it. Arm [차렷] = home -> rest -> motors off.
- A failed return (following error, hand not closed, ...) no longer ends in "support the arm, Enter":
  the arm holds where it stopped and the console offers [다시 홈] (h: the streamer restarts from the
  measured pose, slowly home, hold there to look), [차렷] (r: home -> rest) or [모터 끄기] (Enter alone,
  support the arm first).
- The RH56F1 EtherCAT driver is never started here: bring it up from the s2r
  console. arm5080 has no head, gloves or hands in its rig, so those cards are hidden.

## Meta Quest over USB (default)

Each station's Quest is wired to its PC. The HandUMI Quest App listens on
TCP 65432 on all interfaces, so `adb forward` tunnels the pose stream and the
rig uses `quest_ip: 127.0.0.1`. adb (Google platform-tools) and the pinned APK
(v0.2.1, sha256 checked) live under `~/opt` on each station.

```bash
scripts/quest_usb.sh status    # device authorized? app installed? forwards
scripts/quest_usb.sh install   # first time per Quest
scripts/quest_usb.sh forward   # after every replug or adb restart
scripts/quest_usb.sh unworn    # set up off the head: proximity sensor off + wake (console: 머리 [안 쓰고 시작]); undo: worn
macq tracking pose --device meta
```

The UDP time-sync is not tunnelled, so frames carry the PC receive time
(`clock_synced=false`). Enable Developer Mode on the Quest first; do not start
Quest Link.

### Head camera in the headset: `macq quest-view`

The HandUMI app shows nothing in the headset. To see the head camera, switch
the Quest to the quest-view page (WebXR in the Quest Browser, over USB):

```bash
MACQ_STATION=arm4090 macq quest-view          # terminal A, keep running
scripts/quest_usb.sh view                     # opens the page and enters VR from the PC
MACQ_STATION=arm4090 macq head --backend real --udp-target 127.0.0.1:47121   # terminal B
scripts/quest_usb.sh vr [--status]            # re-enter VR / show the page state
scripts/quest_usb.sh app                      # back to the HandUMI app
```

The page shows the head RealSense image head-locked with a status line
(locked / following, HMD offset from the anchor, camera pan/tilt from home)
and sends the HMD and controller poses; quest-view republishes them as the
HandUMI stream on TCP 65432, so head, arm and recorder connect unchanged.
The head starts locked at home; Space in terminal B follows from the
direction you look at that moment and locks again. A USB re-plug drops the
adb reverse: run `scripts/quest_usb.sh view` again (quest-view warns).
The first time, allow VR in the browser prompt in the headset.

## STEP 2: head (Meta Quest HMD -> Dynamixel pan/tilt)

`macq head` runs as its own process, independent of the arms. It anchors after
the HMD has been tracked for 2 s, then maps yaw -> pan and pitch -> tilt
relative to that moment: deadband -> One Euro -> sign/scale -> window around
home (pan ±20°, tilt ±15° at first) -> 60°/s, 300°/s² limits. Yaw is unwrapped
continuously and held while |pitch| > 75°. HMD loss holds the head; a HOLD
longer than 0.5 s or a > 30° HMD jump (Quest recenter) re-anchors at the
current head pose instead of snapping. Startup refuses another process on the
port (flock + /proc check), a latched hardware error, a wrong motor model or a
head outside its window, and enables torque in place (goal = present); a
failure while torque is off re-enables it in place. A hardware-alert flag
stops at once; other faults stop after 10 faulty cycles in a row. SIGTERM runs
the same cleanup as Ctrl+C. Each run writes
`logs/head/head_<station>_<time>.jsonl`.

```bash
uv sync --extra head ...                 # dynamixel-sdk
macq head                                # fake bus (default): no serial port opened
macq head --axes pan                     # staged: tilt stays at its anchor
macq head --backend real                 # opens head.port; s2r must not hold it
```

Check without hardware: run the mock with a moving HMD and periodic loss,
`python -m motion_acq.tracking.mock_quest_sender --hmd-yaw-amp-deg 30
--hmd-pitch-amp-deg 10 --hmd-loss-every-s 10 --hmd-loss-s 1.5`, then
`macq head --duration-s 25`.

Only arm4090 has a `head:` section (values from sim2real
`config/head_home_rh56f1.yaml`). The pan/tilt `sign` entries are unverified
until the staged hardware test.

## STEP 3: hand (SenseGlove Nova 2 -> RH56F1), arm4090

The RH56F1 driver is EtherCAT (default since 10.04): the s2r console brings it
up on the s2r real ROS domain (`hands.ros_domain_id: 126` in the arm4090 rig);
`macq station --real`, `macq console` and the hand nodes join that domain and
never start the driver themselves.

Pure retargeting lives in `motion_acq.hand` (Python 3.10 safe); the ROS 2
package `ros_ws/src/motion_acq_hand` wraps it for the system interpreter:

| executable | role |
|---|---|
| `hand_node` | glove `/senseglove/glove<serial>/<rh\|lh>/senseglove_states` (best_effort) -> `/hand_<side>/angle_set` at 120 Hz (the sim2real RH56F1 EtherCAT command rate). Rules in `motion_acq.hand.controller`: disabled until `/motion_acq/hand_<side>/enable` (Bool); enable needs a fresh, plausible `angle_actual` (no 0/-1/65535, within each axis range ±100) and subscribed driver topics; starts from the measured pose and walks home (open) before following the glove; `hand_id` taken from `angle_actual`; speed/force re-sent every 1 s; glove older than 0.2 s -> HOLD (nothing published); `angle_actual` lost > 0.5 s -> latched FAULT (disable + enable to clear); disable, Ctrl+C and SIGTERM walk the hand home (open) and then stop; a FAULT leaves it where it is. Params `amplitude` (0-1 of the open->closed travel), `driver_speed`, `driver_force`. `enable_on_start` only on the fake domain. JSONL log + optional UDP sidecar |
| `calibrate` | records the open / fist / thumb_opposed poses -> `configs/hands/calibration/<user>_<side>.yaml` |
| `fake_glove`, `fake_rh56f1` | fake Nova 2 and fake RH56F1 (honours `hand_id` like the vendor driver); refuse to run unless `ROS_DOMAIN_ID=177` and `ROS_LOCALHOST_ONLY=1`, fixed (they use the real driver topic names) |

```bash
scripts/ros_ws_setup.sh             # senseglove_msgs (pinned humble/jazzy commit) + motion_acq_hand
scripts/ros_ws_setup.sh --full      # whole senseglove_ros for the real glove (SenseCom)
scripts/fake_hand_check.sh right 20 # fake calibration + fake chain with glove dropouts -> PASS/FAIL
```

### Nova 2 gloves (real)

One shared pair, `configs/hands/nova2_gloves.yaml`: right `00782`
(E8:6B:EA:C8:16:B2), left `00795` (A0:B7:65:01:91:CE), firmware v2 (BLE).
The recipe follows bumsu's working setup on arm5080 (Pumky-Robot
connect_senseglove.py / monitor_glove.py, inspire_hand senseglove_teleop).

```bash
scripts/ros_ws_setup.sh --full                  # once per host: senseglove_ros + SenseCom 1.9.0
scripts/nova2.sh up                             # desktop session: SenseCom connects both gloves
source ros_ws/install/setup.bash
ros2 launch motion_acq_hand nova2.launch.py     # glove driver, /senseglove/glove<serial>/<rh|lh>/
ros2 run motion_acq_hand calibrate --side right --user op1   # then --side left
scripts/nova2.sh status
```

- SenseCom makes the BLE connection; BlueZ only trusts the gloves (no pairing).
  A glove keeps one connection and a running SenseCom keeps reconnecting it:
  close SenseCom on the other station before using the pair here.
- The driver (ros2_control per glove) refuses to start without SenseCom. If
  SenseCom dies the driver keeps publishing the last values on time: the hand
  node treats 1 s of exactly repeated angles as stale (HOLD).
- Recalibrate after every SenseCom start or glove power cycle (the raw ranges
  move); `macq station --real` rejects a calibration older than the running SenseCom.
- Unworn gloves read 0.0 on every finger joint. Nova 2 has no little-finger
  sensor: pinky follows ring.
- SenseCom also probes serial ports (/dev/ttyUSB*). On arm4090 the head U2D2
  is an FTDI port: check the head still runs cleanly with SenseCom up.
- `-p glove_serial:=00782` reaches a ROS node as 782.0; pass
  `glove_serial:="'00782'"` or `glove_topic:=...` (the station passes the topic).

Mapping: `configs/hands/nova2_to_rh56f1.yaml` (features, poses, RH56F1 joint
ends, filter, 2 rad/s limit, driver speed 2000 / force 600). Features use the
glove joints bumsu's teleop drove the same hand with: finger pip, ring for the
little finger, thumb_pip for the bend, thumb_brake for the rotation. RH56F1 rad ->
register: `configs/hands/rh56f1_hand_map.yaml`, a port of sim2real
`rh56f1_map.py` (numerically identical; parity test runs when sim2real is
checked out next to this repo; touch and mimic not ported). For the first real
runs use a small `amplitude` and lower `driver_speed`/`driver_force`. Unverified until the glove is worn: the
opposed end of `thumb_1` (bumsu kept the thumb rotation fixed for ease of operation).

## Recording (LeRobot): arms + head + hands in one dataset

`macq teleop-record` writes one LeRobot dataset. Head and hand processes stream
each control cycle over UDP to localhost; the recorder aligns them to every
frame by CLOCK_MONOTONIC (`motion_acq.sidecar`) and treats a stale stream like
a lost camera (sensor health gate). Streams per station come from
`recording.sidecars` (arm4090: head 47101, hand_right 47111, hand_left 47112);
`--no-sidecars` records the arms only (arm5080).

| feature | shape | content |
|---|---|---|
| `observation.state`, `action` | arm joints | HandUMI canonical arm layout |
| `observation.head.state`, `action.head` | 2 | pan, tilt (rad) measured / commanded |
| `observation.head.hmd_rel` | 2 | HMD yaw, pitch relative to the anchor (rad) |
| `observation.hand.<side>.state`, `action.hand.<side>` | 6 | RH56F1 `<r\|l>_hj_*` (rad) measured / commanded |
| `observation.glove.<side>.angles` | 20 | raw Nova 2 joints (rad) |
| `observation.{head,hand.<side>}.status` | 1 | -1 missing, 0 idle/disabled, 1 running, 2 hold, 3 fault |

Assistant keyboard (with `--space-start`, the operator's hands are busy):
Space start, Space save (>= 1 s after start), R reset the attempt and home,
Q finish the session, Esc stop. One reader owns the terminal (the upstream
Esc listener used to swallow Space presses).

Fake end to end (no hardware): `scripts/fake_hand_check.sh right` and `left`
once (fake glove calibrations), then `.venv/bin/python scripts/fake_record_check.py`
(mock Quest, fake head bus, fake hands on domain 177, `teleop-record
--fake-robot` with a simulated OpenArm SDK) -> PASS/FAIL on the dataset.

## CPU and real-time (shared with sim2real)

Both stations follow the sim2real CPU plan (`motion_acq.cpu`, a port of
sim2real `policy_control/cpu_plan.py` with a parity test): the two RH56F1
EtherCAT master cores (arm4090: cpu14/15 and their SMT siblings 30/31) stay
free, and every motion_acq process (teleop-record, teleop-real, head, hand
nodes, SenseCom, glove driver, `macq station` and its children) runs on the
general cores (arm4090: 0-13,16-29). The OpenArm streamer thread asks for
SCHED_FIFO 50 like the s2r controller_manager. That needs the RT limit,
opened once per PC with the same files sim2real uses:

```bash
bash scripts/rt_setup.sh --check        # arm4090: already open (rtprio 98)
sudo bash scripts/rt_setup.sh           # arm5080: once, then reboot
.venv/bin/python -m motion_acq.cpu      # this PC's plan and limits
```

Without it the streamer runs at normal priority and `macq station --real`
warns. Hand commands go out at 120 Hz, the s2r RH56F1 EtherCAT command rate.
`MACQ_CPU_PIN=0` (or `S2R_CPU_PIN=0`) turns pinning off.

## Bringing a station up: `macq station`

```bash
MACQ_STATION=arm4090 macq station --fake -- --num-episodes 3          # all fake
MACQ_STATION=arm4090 macq station --real --user op1 --preflight-only  # read-only checks
MACQ_STATION=arm4090 macq station --real --user op1 -- --num-episodes 10
MACQ_STATION=arm5080 macq station --real -- --num-episodes 10          # arms only
```

Head and hands run in their own process groups (logs under `logs/station/`);
`teleop-record` runs in the foreground for the assistant's keys. `--real`
first checks, read-only: Quest USB forward, CAN up with FD 1M/5M and not held
by an s2r bringup, head port free, SenseCom running, RH56F1 driver and glove
topics on the current ROS_DOMAIN_ID, hand calibrations taken since SenseCom started. Any failure stops before
anything starts. Real hands start disabled and are enabled after Enter.
`scripts/fake_record_check.py` drives `macq station --fake` end to end.
