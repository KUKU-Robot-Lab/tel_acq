#!/usr/bin/env python3
"""RH56F1 per-finger range-of-motion check on the real hand (11.04 user: "왼손 가동범위 테스트 각 손가락별로").

MOVES THE REAL HAND: run only with the operator's approval, the EtherCAT master up and nothing else
commanding the hand (console hand_<side> stopped). Arm at rest (motors off) or home.

Order: open all -> each finger alone closes to its manual limit and reopens (others stay open) -> thumb bend
-> thumb rotation (thumb bend open, so it swings clear of the fingers) -> back to open. For every move it
reports the reached register, the error to the target, the time to get there, peak force / current and
the master's position-guard trips (ecat_status has no trips, so a pinned axis shows as a large error).

    source /opt/ros/humble/setup.bash; source ~/rl_ws/robot_control/ros_ws/install/setup.bash
    ROS_DOMAIN_ID=126 python3 scripts/hand_rom_check.py --side left
"""

from __future__ import annotations

import argparse
import json
import sys
import time

SLOTS = ("pinky", "ring", "middle", "index", "thumb_2", "thumb_1")  # master slot order
LO = (900, 900, 900, 900, 1100, 600)     # master ANG_LO (closed end for the four fingers and thumb bend)
HI = (1740, 1740, 1740, 1740, 1350, 1800)
REACH_TOL = 15     # registers: counts as reached
SETTLE_S = 6.0     # give up waiting for a move after this


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", choices=("left", "right"), required=True)
    ap.add_argument("--speed", type=int, default=500, help="speed_set 0..2000 for every slot")
    ap.add_argument("--hold", type=float, default=1.0, help="seconds to hold each end")
    args = ap.parse_args()

    import rclpy
    from rh56f1_interfaces.msg import GetAngleAct1, GetCurrentAct1, GetForceAct1, SetAngle1, SetSpeed1
    from std_msgs.msg import String

    rclpy.init()
    node = rclpy.create_node(f"hand_rom_check_{args.side}")
    ns = f"/hand_{args.side}"
    st: dict = {"angle": None, "force": [0] * 6, "current": [0] * 6, "op": False}

    def on_status(msg: String) -> None:
        d = json.loads(msg.data)
        st["op"] = bool(d.get("op"))  # 1 Hz: angles come from angle_actual
        st["error"] = d.get("error")

    node.create_subscription(String, f"{ns}/ecat_status", on_status, 10)
    node.create_subscription(GetAngleAct1, f"{ns}/angle_actual",
                             lambda m: st.__setitem__("angle", list(m.joint_values)[:6]), 10)
    node.create_subscription(GetForceAct1, f"{ns}/force_actual",
                             lambda m: st.update(force=list(m.joint_values), hand_id=int(m.hand_id)), 10)
    node.create_subscription(GetCurrentAct1, f"{ns}/current_actual",
                             lambda m: st.__setitem__("current", list(m.joint_values)), 10)

    def spin(sec: float) -> None:
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)

    t0 = time.monotonic()
    while time.monotonic() - t0 < 12.0 and not (st["op"] and st["angle"] is not None):
        spin(0.2)  # ecat_status is 1 Hz and its first message can take ~5 s after discovery
    if not st["op"] or st["angle"] is None:
        print("ecat_status 없음 또는 OP 아님: 마스터를 먼저 확인", file=sys.stderr)
        return 2
    if node.count_publishers(f"{ns}/angle_target") or node.count_publishers(f"{ns}/angle_set"):
        print("다른 노드가 손에 명령 중(angle_target/angle_set 발행자 있음): 콘솔 hand 를 먼저 끌 것", file=sys.stderr)
        return 2
    hand_id = st.get("hand_id", 1 if args.side == "left" else 0)
    ang_pub = node.create_publisher(SetAngle1, f"{ns}/angle_set", 10)
    spd_pub = node.create_publisher(SetSpeed1, f"{ns}/speed_set", 10)
    spin(0.5)

    def send(target: list[int]) -> None:
        m = SetAngle1()
        m.hand_id = hand_id
        m.joint_values = [int(v) for v in target]
        ang_pub.publish(m)

    sp = SetSpeed1()
    sp.hand_id = hand_id
    sp.joint_values = [args.speed] * 6
    spd_pub.publish(sp)
    spin(0.3)

    rows = []

    def move(label: str, target: list[int], watch: int | None) -> None:
        send(target)
        t0, peak_f, peak_c = time.monotonic(), 0, 0
        reached_s = None
        while time.monotonic() - t0 < SETTLE_S:
            spin(0.05)
            if watch is not None:
                peak_f = max(peak_f, abs(st["force"][watch]))
                peak_c = max(peak_c, abs(st["current"][watch]))
            if all(abs(a - t) <= REACH_TOL for a, t in zip(st["angle"], target)):
                reached_s = time.monotonic() - t0
                break
        spin(args.hold)
        if watch is not None:
            peak_f = max(peak_f, abs(st["force"][watch]))
            a = st["angle"][watch]
            rows.append((label, target[watch], a, a - target[watch], reached_s, peak_f, peak_c, st.get("error")))
            ok = "도달" if reached_s is not None else "미도달"
            print(f"{label:<16} 목표 {target[watch]:>5} 실제 {a:>5} 차 {a - target[watch]:>+4} "
                  f"{ok} {reached_s or SETTLE_S:4.1f}s 힘 {peak_f:>5} g 전류 {peak_c:>4} mA 오류 {st.get('error')}",
                  flush=True)

    start = list(st["angle"])
    opened = [HI[0], HI[1], HI[2], HI[3], HI[4], start[5]]
    print(f"시작 각도 {start}", flush=True)
    move("전체 펴기", opened, None)
    for i in range(4):
        tgt = list(opened)
        tgt[i] = LO[i]
        move(f"{SLOTS[i]} 쥐기", tgt, i)
        move(f"{SLOTS[i]} 펴기", opened, i)
    tgt = list(opened)
    tgt[4] = LO[4]
    move("thumb_2 굽히기", tgt, 4)
    move("thumb_2 펴기", opened, 4)
    for end in (HI[5], LO[5], start[5]):
        tgt = list(opened)
        tgt[5] = end
        move(f"thumb_1 → {end}", tgt, 5)
    print("끝: 전체 편 자세에서 멈춤(콘솔 hand 를 다시 켜면 노드가 이어 받는다)", flush=True)
    print(json.dumps(rows, ensure_ascii=False, default=int))
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
