"""Read-only preparation for a supervised NERO test. Physical execution is unavailable."""
from copy import copy
import os
import queue
import select
import sys
from threading import Event, Thread
import time

import nero_real_platform as platform
from nero_real_bridge import stamp_ns
from nero_real_state import ARM_TOPIC, JOINT_TOPIC, JOINTS, joint_values
from nero_real_test_guard import Inhibit, Limits, assess

# Observation thresholds only. No values here authorize physical motion.
OBSERVATION = Limits(.5, ((-2.70526, 2.70526), (-1.74, 1.74), (-2.75, 2.75),
                          (-1.01, 2.14), (-2.75, 2.75), (-.73, .95),
                          (-1.5708, 1.5708)), 5., .02)
HELP = '''i：状态和位置差分速度  f：FK 对比
p joints / p pose：仅规划预览  e：显示执行锁定原因
s + Enter：锁存本程序的停止请求  Ctrl+C / q：锁存并退出
help：帮助'''
BLOCKER = '真机执行锁定：未确认 JS 模式下可靠的停止、持位和停稳确认方式。'


class TestProcesses(platform.ViewProcesses):
    def interrupt(self, signum, frame):
        self.inhibit.request('Ctrl+C 或退出信号')
        super().interrupt(signum, frame)


class TestConsole(platform.Console):
    def __init__(self, node, processes, stream):
        super().__init__(node, processes, stream)
        self.inhibit = processes.inhibit
        self.commands = queue.Queue(maxsize=16)
        self.finished = Event()
        self.observation = (None, None, None, False)
        self.arm_seen = False
        self.joints_seen = False
        self.planning = False

    def pump(self, timeout=.05):
        super().pump(timeout)
        joint_history = self.feedback.history[JOINT_TOPIC]
        previous, current, received = None, None, None
        if joint_history:
            self.joints_seen = True
            received, msg = joint_history[-1]
            current = self.sample(msg)
            if len(joint_history) >= 2:
                previous = self.sample(joint_history[-2][1])
        arm = self.feedback.fresh(ARM_TOPIC)
        self.arm_seen |= arm is not None
        fault = self.arm_seen and (arm is None or arm.arm_status != 0 or arm.err_status != 0
                                  or any(arm.joint_angle_limit) or any(arm.communication_status_joint))
        self.observation = (received, previous, current, fault)
        if self.planning and self.inhibit.reason:
            raise RuntimeError('规划结果已作废，停止锁存')

    @staticmethod
    def sample(msg):
        joints = joint_values(msg)
        return stamp_ns(msg) / 1e9, tuple(joints[name] for name in JOINTS)

    def watch(self):
        while not self.finished.wait(.02):
            received, previous, current, fault = self.observation
            if not self.joints_seen:
                continue
            reason = assess(OBSERVATION, time.monotonic(), received, previous, current,
                            status_fault=fault)
            if reason:
                self.inhibit.request(reason)

    def read_commands(self):
        data = b''
        while not self.finished.is_set():
            if not select.select([sys.stdin], [], [], .1)[0]:
                continue
            chunk = os.read(sys.stdin.fileno(), 4096)
            if not chunk:
                self.inhibit.request('输入结束')
                self.finished.set()
                return
            data += chunk
            while b'\n' in data:
                line, data = data.split(b'\n', 1)
                tokens = line.decode(errors='replace').lower().split()
                if tokens in (['s'], ['q']):
                    self.inhibit.request('人工停止' if tokens == ['s'] else '人工退出')
                    print('已锁存软件禁止；未发送设备停止命令；实体停稳 UNKNOWN。', flush=True)
                    if tokens == ['q']:
                        self.finished.set()
                        return
                elif tokens:
                    try:
                        self.commands.put_nowait(tokens)
                    except queue.Full:
                        print('命令过多，已拒绝该输入', flush=True)

    def call(self, client, request):
        response = super().call(client, request)
        if self.planning and self.inhibit.reason:
            raise RuntimeError('规划结果已作废，停止锁存')
        return response

    def report_state(self):
        # V1 prints a driver velocity column which may be fixed to zero.
        # Mask that field for display and give a separate position-based estimate.
        history = self.feedback.history[JOINT_TOPIC]
        rows = list(history)
        try:
            history.clear()
            for received, msg in rows:
                display = copy(msg)
                display.velocity = []
                history.append((received, display))
            self.feedback.display()
        finally:
            history.clear()
            history.extend(rows)
        received, previous, current, _ = self.observation
        if (received is not None and time.monotonic() - received <= OBSERVATION.feedback_timeout_s
                and self.feedback.fresh(JOINT_TOPIC) is not None and previous is not None
                and 0 < (dt := current[0] - previous[0]) <= OBSERVATION.feedback_timeout_s):
            speeds = [round((a - b) / dt, 4) for a, b in zip(current[1], previous[1])]
            print(f'七轴差分速度 {speeds} rad/s，采样间隔 {dt*1000:.1f} ms（仅观察）')
        else:
            print('七轴差分速度 UNKNOWN')
        print(f'锁存原因：{self.inhibit.reason or "无"}；实体停稳 UNKNOWN。')

    def run(self):
        print(BLOCKER)
        print(HELP)
        print('NERO TEST [只读]> ', end='', flush=True)
        threads = [Thread(target=target, daemon=True) for target in (self.watch, self.read_commands)]
        for thread in threads:
            thread.start()
        last_reason = None
        try:
            while not self.finished.is_set() and platform.rclpy.ok():
                self.pump()
                reason = self.inhibit.reason
                if reason != last_reason:
                    print(f'停止锁存：{reason}；实体停稳 UNKNOWN。', flush=True)
                    last_reason = reason
                try:
                    args = self.commands.get_nowait()
                except queue.Empty:
                    continue
                try:
                    if args == ['i']:
                        self.report_state()
                    elif args == ['f']:
                        self.compare_fk()
                    elif args[:1] == ['p']:
                        self.planning = True
                        self.pump(timeout=0.)
                        self.plan_once(args[1:])
                    elif args == ['e']:
                        print(BLOCKER)
                    elif args == ['help']:
                        print(HELP)
                    else:
                        print('未知命令，输入 help')
                except (RuntimeError, ValueError) as exc:
                    print(exc)
                finally:
                    self.planning = False
                print('NERO TEST [只读]> ', end='', flush=True)
        finally:
            self.finished.set()
            for thread in threads:
                thread.join(timeout=.25)


def main():
    inhibit = Inhibit()

    class RunProcesses(TestProcesses):
        def __init__(self):
            super().__init__()
            self.inhibit = inhibit

    # Reuse V1 in this process only. Keep the same lock and Domain 109.
    platform.ViewProcesses = RunProcesses
    platform.Console = TestConsole
    print(BLOCKER, flush=True)
    result = platform.main()
    if inhibit.reason:
        print(f'退出锁存：{inhibit.reason}；实体停稳 UNKNOWN。', flush=True)
    return result


if __name__ == '__main__':
    sys.exit(main())
