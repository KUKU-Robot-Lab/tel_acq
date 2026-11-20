#!/usr/bin/env bash
# 콘솔 띄우기 전 점검 (docs/CONSOLE.md "0. 시작 전 확인"). 읽기만 한다: 장치를 켜거나 바꾸지 않는다.
#   scripts/preflight.sh            # 종료 코드 = 실패 항목 수
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATION="${MACQ_STATION:-arm4090}"
CFG="$ROOT/configs/stations/$STATION.yaml"
FAIL=0
# bumsu 11.18: with a vision: section the Quest and the cameras are on that PC; check them there over ssh
VSSH=$(awk '/^vision:/{v=1;next} v&&/^[^ #]/{v=0} v&&$1=="ssh:"{print $2}' "$CFG" 2>/dev/null)
vrun() {  # run a shell command where the Quest and cameras are
  if [ -n "$VSSH" ]; then ssh -o BatchMode=yes -o ConnectTimeout=3 "$VSSH" "$1"; else bash -c "$1"; fi
}
ADB='a=$(command -v adb || echo "$HOME/opt/platform-tools/adb"); "$a"'

ok()   { printf '  \e[32m[OK]\e[0m   %s\n' "$1"; }
bad()  { printf '  \e[31m[실패]\e[0m %s\n' "$1"; shift; for h in "$@"; do printf '         → %s\n' "$h"; done; FAIL=$((FAIL+1)); }
note() { printf '  \e[33m[확인]\e[0m %s\n' "$1"; }
step() { printf '\n\e[1m%s\e[0m\n' "$1"; }

echo "macq 콘솔 시작 전 점검 (station: $STATION)"

step "0-0. 배선 잠금 (11.20: 목 U2D2=4090, 콘솔·녹화=5090, 두 PC 같은 코드)"
if [ "$STATION" = "arm4090" ]; then
  LAYOUT=$(cd "$ROOT" && env -u PYTHONPATH .venv/bin/python -m motion_acq.console.layout 2>&1)
  if [ -z "$LAYOUT" ]; then ok "배선·코드 잠금 그대로"
  else while IFS= read -r line; do bad "$line"; done <<< "$LAYOUT"
       note "U2D2 를 5090 으로 옮기거나 목 실행 코드를 바꾸지 말 것 (src/motion_acq/console/layout.py 맨 위)"
  fi
fi

step "0-1. s2r 쪽이 팔·목을 놓았나"
p=$(pgrep -af "[r]os2_control_node|[o]penarm.bimanual")
[ -z "$p" ] && ok "팔 bringup 없음 (CAN 비어 있음)" \
  || bad "s2r 팔 bringup 이 CAN 을 잡고 있다: $(echo "$p" | head -1 | cut -c1-80)" \
         "팔이 rest 인지 본 뒤 s2r 콘솔(127.0.0.1:8091)에서 pd → 손 상태 노드 → 팔 bringup 순으로 끈다" \
         "남의 세션일 수 있으니 쓰는 사람에게 먼저 묻는다"
p=$(vrun 'pgrep -af "[h]ead_joint_publisher"' 2>/dev/null)  # 11.20: the neck is on the vision PC with s2r too
[ -z "$p" ] && ok "s2r 목 노드 없음" || bad "s2r 목 노드가 U2D2 를 열고 있다" "s2r 콘솔에서 목 노드를 끈다"
pgrep -f "[r]h56f1_ecat_node|[r]h56f1_driver" >/dev/null \
  && note "s2r 손 드라이버가 떠 있다 (괜찮다: 콘솔이 그대로 쓴다. s2r pd 만 꺼져 있으면 된다)" \
  || ok "손 드라이버 없음 (콘솔이 띄운다)"

step "0-2. 팔 자세·전원 (눈으로)"
note "양팔이 rest(받침)에 있고 팔 모터 전원 스위치가 켜져 있다"
note "팔 주변에 사람·물건이 없다 (rest → home 은 어깨를 먼저 벌린다)"

step "0-3. CAN-FD (1 M / 5 M)"
for c in can0 can1; do
  d=$(ip -details link show "$c" 2>/dev/null)
  if [ -z "$d" ]; then bad "$c 없음" "PCAN USB 케이블을 확인한다"; continue; fi
  why=()
  grep -q "UP,LOWER_UP" <<<"$d"         || why+=("DOWN")
  grep -q "<FD>" <<<"$d"                || why+=("FD 꺼짐")
  grep -q "state ERROR-ACTIVE" <<<"$d"  || why+=("$(grep -o 'state [A-Z-]*' <<<"$d" | head -1)")
  grep -q "bitrate 1000000" <<<"$d"     || why+=("bitrate≠1M")
  grep -q "dbitrate 5000000" <<<"$d"    || why+=("dbitrate≠5M")
  [ ${#why[@]} -eq 0 ] && ok "$c UP · FD · ERROR-ACTIVE · 1M/5M" \
    || bad "$c: ${why[*]}" "python3 ~/rl_ws/sim2real/scripts/setup/can_up.py can0 can1   (바꿀 것 미리 보기)" \
                           "python3 ~/rl_ws/sim2real/scripts/setup/can_up.py can0 can1 --execute" \
                           "팔 프로그램이 CAN 을 쓰는 중에는 내리지 않는다"
done

step "0-4. 목 U2D2${VSSH:+ (영상 PC)}"
U2D2=$(vrun 'ls /dev/serial/by-id/*FT763P8T* 2>/dev/null | head -1' 2>/dev/null)
if [ -z "$U2D2" ]; then
  bad "U2D2(FT763P8T) 없음${VSSH:+ (영상 PC)}" "USB 케이블을 다시 꽂거나 다른 포트로" "journalctl -k | grep -E 'FT763|Cannot enable'"
else
  u=$(vrun "fuser $U2D2 2>/dev/null" 2>/dev/null | xargs)
  [ -z "$u" ] && ok "U2D2 잡힘, 쓰는 프로세스 없음" || bad "U2D2 를 PID $u 가 쓰는 중" "ps -fp $u 로 확인 후 그 프로그램을 끈다"
fi
note "목 모터 전원이 켜져 있다"

if [ -n "$VSSH" ]; then
  step "0-0. 영상 PC ($VSSH: Quest·카메라)"
  if vrun true 2>/dev/null; then ok "ssh 접속됨 (비밀번호 없이)"
  else bad "영상 PC 에 ssh 안 됨" "이 PC 에서 한 번: ssh-copy-id $VSSH" "LAN 선과 영상 PC 전원 확인" "ssh 가 안 되면 아래 영상 PC 항목도 모두 실패로 나온다"; fi
  n=$(vrun "lsusb | grep -c 8086:0b3a" 2>/dev/null)
  [ "${n:-0}" -ge 1 ] && ok "머리 D435i 잡힘 (영상 PC)" || bad "영상 PC 에 머리 D435i 없음" "D435i USB 를 영상 PC 에 꽂는다"
fi

step "0-5. 손목 D405 두 대${VSSH:+ (영상 PC)}"
n=$(vrun "lsusb | grep -c 8086:0b5b" 2>/dev/null); n=${n:-0}
[ "$n" -eq 2 ] && ok "lsusb 에 D405 $n 대" || bad "D405 가 $n 대 (2 대여야 함)" "손목 카메라 USB 케이블을 확인한다"
for side in right_wrist left_wrist; do
  dev=$(grep -A2 "^  $side:" "$CFG" 2>/dev/null | grep -o '/dev/v4l/[^ ]*')
  [ -z "$dev" ] && { note "$side: $STATION 설정에 없음 (건너뜀)"; continue; }
  if ! vrun "test -e $dev" 2>/dev/null; then bad "$side 장치 없음: ${dev##*_}" "그 손의 D405 케이블을 확인한다"; continue; fi
  u=$(vrun "fuser $dev 2>/dev/null" 2>/dev/null | xargs)
  [ -z "$u" ] && ok "$side 잡힘, 쓰는 프로세스 없음" || bad "$side 를 PID $u 가 쓰는 중" "RealSense Viewer·미리보기 창을 닫는다"
done

step "0-6. Quest 3${VSSH:+ (영상 PC)}"
a=$(vrun "$ADB devices -l" 2>/dev/null)
if grep -q "model:Quest_3" <<<"$a"; then ok "Quest 3 연결·허용됨"
elif grep -q "unauthorized" <<<"$a"; then bad "Quest 가 unauthorized" "헤드셋을 쓰고 'USB 디버깅 허용'을 누른다 (항상 허용 체크)"
else bad "Quest 없음" "USB-C 로 꽂고 헤드셋을 켠다 (개발자 모드, Quest Link 는 켜지 않는다)"; fi
note "컨트롤러 두 개가 켜져 있다 (둘 다 추적돼야 Space 가 먹는다)"

step "0-7. 장갑 블루투스"
bluetoothctl list 2>/dev/null | grep -q Controller && ok "블루투스 동글 있음" \
  || bad "블루투스 컨트롤러 없음" "동글을 꽂는다 (없으면 장갑 연결이 오류 없이 실패한다)"
pgrep -x SenseCom >/dev/null && note "이 PC 에 SenseCom 이 이미 떠 있다 (콘솔 [연결]이 다시 쓴다)"
note "장갑 두 개 전원 LED 가 켜져 있고, 다른 PC 의 SenseCom 은 꺼져 있다"

step "0-8. GPU"
g=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null)
[ -n "$g" ] && note "GPU 사용률·메모리: $g (다른 세션 작업은 내리지 말고 먼저 묻는다)" || bad "nvidia-smi 실패" "드라이버 상태를 확인한다"

step "콘솔"
curl -s -m 1 http://127.0.0.1:8790/api/ping >/dev/null \
  && note "8790 에 콘솔이 이미 떠 있다 (원본·사본 중 하나만 띄운다)" || ok "8790 비어 있음"

echo
[ $FAIL -eq 0 ] && printf '\e[32m자동 점검 통과.\e[0m [확인] 항목을 눈으로 본 뒤:\n  MACQ_STATION=%s .venv/bin/macq console --real\n' "$STATION" \
                || printf '\e[31m실패 %d 건.\e[0m 위 → 안내대로 고친 뒤 다시 돌린다.\n' "$FAIL"
exit $FAIL
