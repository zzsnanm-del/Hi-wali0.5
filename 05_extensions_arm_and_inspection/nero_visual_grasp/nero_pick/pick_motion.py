#!/usr/bin/env python3
"""NERO 运动执行进程：直调 pyAgxArm，全程 move_j 执行已验证关节角，急停/复位/使能随时无条件生效。"""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time

sys.path.insert(0, str(Path.home() / 'robot_ws/pyAgxArm'))

LOG_PATH = Path(__file__).resolve().parent / "pick.log"
ARM_STATUS = {
    0x00: "正常", 0x01: "急停", 0x02: "无解", 0x03: "奇异点", 0x04: "目标角度超限",
    0x05: "关节通信异常", 0x06: "关节抱闸未打开", 0x07: "碰撞", 0x08: "示教超速",
    0x09: "关节状态异常", 0x0A: "其它异常",
}

ARM = GRIPPER = None
SPEED, TOL_MM, TOL_DEG, JOINT_TOL_RAD, TIMEOUT = 5, 2.0, 1.5, math.radians(0.6), 60.0
ACTIONS = queue.Queue()
STATE_LOCK = threading.Lock()
CAN_LOCK = threading.Lock()
LOG_LOCK = threading.Lock()
CANCEL_GEN = 0


class Aborted(Exception):
    pass


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S.%f')[:-3]}] {msg}"
    print(line, flush=True)
    with LOG_LOCK:
        try:
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def cancel_all():
    global CANCEL_GEN
    with STATE_LOCK:
        CANCEL_GEN += 1
    while not ACTIONS.empty():
        try:
            ACTIONS.get_nowait()
        except queue.Empty:
            break


def arm_fault():
    st = ARM.get_arm_status()
    if st is None:
        return None
    if st.msg.arm_status or st.msg.err_code:
        name = ARM_STATUS.get(st.msg.arm_status, hex(st.msg.arm_status))
        return f"arm_status={name}({st.msg.arm_status:#x}) err_code={st.msg.err_code:#x}"
    return None


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def pose_error(actual, target):
    pos_m = math.dist(actual[:3], target[:3])
    ra, rb = rpy_matrix(*actual[3:]), rpy_matrix(*target[3:])
    tr = sum(ra[i][k] * rb[i][k] for i in range(3) for k in range(3))
    return pos_m, math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5)))


def run_async(label, fn):
    def worker():
        try:
            ok = fn()
            log(f"  {label} {'成功' if ok else '未确认'} · {ARM.get_joints_enable_status_list()}")
        except Exception as exc:
            log(f"  {label} 异常 · {exc}")

    threading.Thread(target=worker, daemon=True).start()


def reader():
    """estop/reset 零阻塞发 CAN；enable/disable 异步执行，永不阻塞急停。"""
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except ValueError:
            continue
        act = msg.get("action")
        if act in ("estop", "stop"):
            cancel_all()
            with CAN_LOCK:
                ARM.electronic_emergency_stop()
            log("  急停已触发")
        elif act == "reset":
            cancel_all()
            with CAN_LOCK:
                ARM.reset()
            log("  已复位")
        elif act == "enable":
            run_async("使能", ARM.enable)
        elif act == "disable":
            cancel_all()
            run_async("失能", ARM.disable)
        elif act == "quit":
            cancel_all()
            ACTIONS.put(None)
            return
        else:
            with STATE_LOCK:
                ACTIONS.put((CANCEL_GEN, msg))
    cancel_all()
    ACTIONS.put(None)


def status(_msg, _gen):
    j, f, g, s = ARM.get_joint_angles(), ARM.get_flange_pose(), GRIPPER.get_gripper_status(), ARM.get_arm_status()
    if j is None or f is None or g is None:
        return {"ok": False, "detail": "机械臂或夹爪反馈缺失"}
    return {
        "ok": True, "detail": "状态", "q": list(j.msg), "flange": list(f.msg),
        "jaw_mm": g.msg.value * 1000.0, "force_n": g.msg.force,
        "enabled": ARM.get_joints_enable_status_list(),
        "arm_status": s.msg.arm_status if s else None, "err_code": s.msg.err_code if s else None,
    }


def wait_until(label, gen, check, watch_fault=True):
    started = time.monotonic()
    deadline, detail = started + TIMEOUT, ""
    while True:
        if CANCEL_GEN != gen:
            raise Aborted(f"{label} 已中断")
        if watch_fault and time.monotonic() - started > 0.35:
            fault = arm_fault()
            if fault:
                raise Aborted(f"{label} 控制器报错 · {fault}")
        done, detail = check()
        if done:
            log(f"  {label} 到位 · {detail}")
            return
        if time.monotonic() > deadline:
            fault = arm_fault()
            extra = f" · {fault}" if fault else ""
            raise Aborted(f"{label} 超时 · {detail}{extra}")
        time.sleep(0.03)


def check_ready(gen):
    if CANCEL_GEN != gen:
        raise Aborted("任务已中断")
    en = ARM.get_joints_enable_status_list()
    if not en or not all(en):
        raise Aborted(f"关节未使能 {en} · 先按 N 使能")


def send_move_j(target, gen, label, repeats=2):
    """分开发送速度与两遍关节目标，避免 CAN 突发丢帧；间隙不持锁，不阻塞急停。"""
    with CAN_LOCK:
        if CANCEL_GEN != gen:
            raise Aborted(f"{label} 已中断")
        ARM.set_speed_percent(SPEED)
    time.sleep(0.01)
    for i in range(repeats):
        with CAN_LOCK:
            if CANCEL_GEN != gen:
                raise Aborted(f"{label} 已中断")
            ARM.move_j(target)
        if i + 1 < repeats:
            time.sleep(0.02)


def move_j(joints, label, gen, tol_deg=0.5):
    check_ready(gen)
    target = [float(v) for v in joints]
    tol_rad = math.radians(tol_deg)
    stall_eps = math.radians(0.05)
    log(f"  {label} · move_j -> {[round(v, 3) for v in target]}")
    send_move_j(target, gen, label, repeats=2)

    last_q, still_since, resent = None, time.monotonic(), False

    def check():
        nonlocal last_q, still_since, resent
        fb = ARM.get_joint_angles()
        if fb is None:
            return False, "无关节反馈"
        q = list(fb.msg)
        errs = [a - b for a, b in zip(q, target)]
        max_err = max(abs(e) for e in errs)
        if max_err <= tol_rad:
            return True, f"最大关节差 {math.degrees(max_err):.2f}°"
        per_axis = "[" + ", ".join(f"{math.degrees(e):+.2f}°" for e in errs) + "]"
        detail = f"最大关节差 {math.degrees(max_err):.2f}° · 各轴 {per_axis}"
        now = time.monotonic()
        if last_q is None or max(abs(a - b) for a, b in zip(q, last_q)) > stall_eps:
            last_q, still_since = q, now
        elif not resent and now - still_since >= 1.5:
            resent = True
            log(f"  {label} 停滞 1.5s，自动补发 move_j · {detail}")
            send_move_j(target, gen, label, repeats=2)
            last_q, still_since = q, time.monotonic()
        elif resent and now - still_since >= 2.0:
            fault = arm_fault()
            extra = f" · {fault}" if fault else ""
            raise Aborted(f"{label} 停滞中止 · {detail}{extra}")
        return False, detail

    wait_until(label, gen, check)


def move_pose(goal, label, gen, linear=True):
    check_ready(gen)
    target = [float(v) for v in goal]
    log(f"  {label} · {'move_l' if linear else 'move_p'} -> {[round(v, 4) for v in target]}")
    with CAN_LOCK:
        if CANCEL_GEN != gen:
            raise Aborted(f"{label} 已中断")
        ARM.set_speed_percent(SPEED)
        (ARM.move_l if linear else ARM.move_p)(target)

    def arrived():
        fb = ARM.get_flange_pose()
        if fb is None:
            return False, "无法兰反馈"
        pos_m, rot_rad = pose_error(fb.msg, target)
        return pos_m * 1000.0 <= TOL_MM and math.degrees(rot_rad) <= TOL_DEG, f"位置差 {pos_m * 1000:.1f} mm · 姿态差 {math.degrees(rot_rad):.1f}°"

    wait_until(label, gen, arrived)


def gripper(width_mm, force, label, gen, closing=False):
    if CANCEL_GEN != gen:
        raise Aborted(f"{label} 已中断")
    target_m, force = max(0.0, float(width_mm) / 1000.0), float(force)
    log(f"  {label} · 夹爪 {width_mm:.1f} mm · {force:g} N")
    with CAN_LOCK:
        if CANCEL_GEN != gen:
            raise Aborted(f"{label} 已中断")
        GRIPPER.move_gripper_m(value=target_m, force=force)
    started, stable, since, last = time.monotonic(), None, time.monotonic(), [0.0, 0.0]

    def done():
        nonlocal stable, since
        fb = GRIPPER.get_gripper_status()
        if fb is None:
            return False, "无夹爪反馈"
        val, f = fb.msg.value, fb.msg.force
        last[0], last[1] = val * 1000.0, f
        detail = f"开口 {val * 1000:.1f} mm · 力 {f:.2f} N"
        if abs(val - target_m) <= 0.0015:
            return True, detail
        if closing and time.monotonic() - started >= 0.35:
            now = time.monotonic()
            if stable is None or abs(val - stable) > 0.0005:
                stable, since = val, now
            elif now - since >= 0.4:
                return True, f"稳定接触 · {detail}"
        return False, detail

    wait_until(label, gen, done, watch_fault=False)
    return last[0], last[1]


def grasp(msg, gen):
    """全程使用 nero_filter 已验证的合法关节角：接近 -> 开爪 -> 到位停稳 -> 收紧 -> 原路抬起。"""
    f = float(msg.get("force", 1.0))
    move_j(msg["approach_q"], "接近", gen, tol_deg=0.35)
    gripper(msg["open_mm"], f, "开爪", gen, closing=False)
    if msg.get("grasp_q") is not None:
        move_j(msg["grasp_q"], "到位", gen, tol_deg=0.25)
    else:
        move_pose(msg["grasp_pose"], "到位", gen, linear=True)
    time.sleep(0.15)
    if CANCEL_GEN != gen:
        raise Aborted("到位 已中断")
    fb = ARM.get_flange_pose()
    if fb is not None and msg.get("grasp_pose") is not None:
        pos_m, rot_rad = pose_error(fb.msg, msg["grasp_pose"])
        log(f"  到位实测法兰差 · 位置 {pos_m * 1000:.1f} mm · 姿态 {math.degrees(rot_rad):.2f}° · 实测 {[round(v, 4) for v in fb.msg]}")
    jaw_mm, jaw_f = gripper(msg["close_mm"], f, "收紧", gen, closing=True)
    move_j(msg["approach_q"], "抬起", gen, tol_deg=0.5)
    return {"ok": True, "detail": f"抓取完成 · 闭合 {jaw_mm:.1f} mm · 力 {jaw_f:.2f} N", "jaw_mm": jaw_mm, "force_n": jaw_f}


def lift_joints(q, dj2=0.20, dj4=0.25, j2_cap=0.35):
    """在关节空间向上抬肩/展肘，保证不超限地将末端抬升到高空。"""
    out = [float(v) for v in q]
    out[1] = max(0.05, min(out[1] - dj2, j2_cap)) if j2_cap is not None else max(0.05, out[1] - dj2)
    out[3] = min(out[3], max(0.65, out[3] - dj4))
    return out


def home(msg, gen):
    move_j(msg["home_q"], "回原位", gen)
    return {"ok": True, "detail": "已回原位"}


def place(msg, gen):
    """门字形投放：先原地抬高 → 空中平移到投放点上方 → 下降到位 → 放下 → 自动回原位。"""
    f = float(msg.get("force", 1.0))
    if msg.get("drop_q") is not None:
        drop_q = [float(v) for v in msg["drop_q"]]
        cur_fb = ARM.get_joint_angles()
        cur_q = list(cur_fb.msg) if cur_fb is not None else None
        if cur_q is not None and max(abs(a - b) for a, b in zip(cur_q, drop_q)) > 0.15:
            move_j(lift_joints(cur_q, dj2=0.20, dj4=0.25, j2_cap=0.35), "高空抬起", gen)
            drop_above = msg.get("drop_above_q") or lift_joints(drop_q, dj2=0.16, dj4=0.08, j2_cap=None)
            move_j(drop_above, "空中平移", gen)
        move_j(drop_q, "下降投放", gen)
        gripper(msg["release_mm"], f, "放下", gen, closing=False)
        if msg.get("home_q") is not None:
            move_j(msg["home_q"], "回原位", gen)
            return {"ok": True, "detail": "投放完成并已回原位"}
        return {"ok": True, "detail": "投放完成"}
    if msg.get("approach_pose") is not None:
        move_pose(msg["approach_pose"], "转移", gen, linear=False)
        move_pose(msg["drop_pose"], "下降", gen, linear=True)
        gripper(msg["release_mm"], f, "放下", gen, closing=False)
        move_pose(msg["approach_pose"], "回撤", gen, linear=True)
    else:
        move_pose(msg["drop_pose"], "投放点", gen, linear=False)
        gripper(msg["release_mm"], f, "放下", gen, closing=False)
    if msg.get("home_q") is not None:
        move_j(msg["home_q"], "回原位", gen)
        return {"ok": True, "detail": "投放完成并已回原位"}
    return {"ok": True, "detail": "投放完成"}


HANDLERS = {"status": status, "grasp": grasp, "place": place, "home": home}


def main():
    global ARM, GRIPPER, SPEED, TOL_MM, TIMEOUT
    p = argparse.ArgumentParser(description="NERO 运动执行进程")
    p.add_argument("--speed", type=int, default=5)
    p.add_argument("--tol-mm", type=float, default=2.0)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--channel", default="can0")
    args = p.parse_args()
    SPEED, TOL_MM, TIMEOUT = args.speed, args.tol_mm, args.timeout

    from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config

    reply = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V112,
                                interface="socketcan", channel=args.channel)
    ARM = AgxArmFactory.create_arm(cfg)
    ARM.connect()
    try:
        GRIPPER = ARM.init_effector(ARM.OPTIONS.EFFECTOR.AGX_GRIPPER)
        time.sleep(0.3)
        log(f"运动栈已连接 ({args.channel}) · 速度 {SPEED}% · 容差 {TOL_MM:g} mm · 超时 {TIMEOUT:g} s · 日志 {LOG_PATH}")
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: (cancel_all(), ACTIONS.put(None)))
        threading.Thread(target=reader, daemon=True).start()
        while (item := ACTIONS.get()) is not None:
            gen, msg = item
            act = msg.get("action")
            try:
                if act in ("grasp", "place") and CANCEL_GEN != gen:
                    raise Aborted("任务已取消")
                res = HANDLERS[act](msg, gen)
            except Aborted as exc:
                res = {"ok": False, "detail": str(exc)}
            except Exception as exc:
                res = {"ok": False, "detail": f"执行失败 · {exc}"}
            reply.write(json.dumps(res, allow_nan=False) + "\n")
            log(f"  -> {res['detail']}")
    finally:
        try:
            ARM.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()
