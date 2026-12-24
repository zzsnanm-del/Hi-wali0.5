"""Go2 高层速度接口。独立子进程运行 Unitree SDK2（通过环境变量显式按 IP 绑定 CycloneDDS，避免多 IP eth0 错绑到其他传感器网段）。

Provenance: recovered from historical session archived (2026-12-17 Jetson ~/robot_ws/lightnav-0.5/adapter.py);
hardcoded internal IPv4 addresses replaced with GO2_DDS_LOCAL_IP environment variable and RFC 5737 placeholder.
"""
import json
import os
import socket
import subprocess
import sys
from select import select
from pathlib import Path

# 运行真机前请设为 Go2 机载网口对应的本地 IPv4 地址（例如通过环境变量 GO2_DDS_LOCAL_IP 注入）
GO2_LOCAL_IP = os.environ.get("GO2_DDS_LOCAL_IP", "192.0.2.18")


class PreviewSportClient:
    """干跑预览用替身，仅返回指令文本。"""

    def Move(self, vx, vy, vyaw):
        return f"Move(vx={vx:.3f}, vy={vy:.3f}, vyaw={vyaw:.3f})"

    def StopMove(self):
        return "StopMove()"


def init_sdk2_channel(address=GO2_LOCAL_IP):
    """按 IPv4 地址显式绑定 CycloneDDS，防止 eth0 多 IP 时误绑到其他子网。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent / ".deps"))
    try:
        from unitree_sdk2py.core import channel as sdk_channel
    finally:
        sys.path.pop(0)
    # 将 SDK 默认模板中的 name="$__IF_NAME__$" 改为 address="$__IF_NAME__$"
    if 'name="$__IF_NAME__$"' in sdk_channel.ChannelConfigHasInterface:
        sdk_channel.ChannelConfigHasInterface = sdk_channel.ChannelConfigHasInterface.replace(
            'name="$__IF_NAME__$"', 'address="$__IF_NAME__$"'
        )
    sdk_channel.ChannelFactoryInitialize(0, address)


class Go2Adapter:
    def __init__(self, sport):
        self.sport = sport

    @classmethod
    def connect(cls, address=GO2_LOCAL_IP):
        init_sdk2_channel(address)
        sys.path.insert(0, str(Path(__file__).resolve().parent / ".deps"))
        try:
            from unitree_sdk2py.go2.sport.sport_client import SportClient
        finally:
            sys.path.pop(0)

        sport = SportClient()
        sport.SetTimeout(0.3)
        sport.Init()
        return cls(sport)

    def move(self, vx, vy, wz):
        return self.sport.Move(float(vx), float(vy), float(wz))

    def follow(self, v, w):
        return self.move(v, 0.0, w)

    def stop(self):
        return self.sport.StopMove()


class MotorBridge:
    """跟随会话启动时即就绪，直接将 MPC 速度发给独立 SDK2 子进程。"""

    def __init__(self, dry_run=False):
        self.dry_run = dry_run
        self.preview = Go2Adapter(PreviewSportClient())
        self.proc = None
        self.tx = None
        self.last_error = ""
        if not dry_run:
            self.tx, rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            with rx:
                self.proc = subprocess.Popen([sys.executable, "-Bu", __file__, "--drive"], stdin=rx)
            self.tx.setblocking(False)

    def follow(self, v, w):
        text = self.preview.follow(v, w)
        if self.proc is not None and self.proc.poll() is not None:
            self.last_error = f"SDK2 运动子进程已退出 (rc={self.proc.returncode})"
            return text
        if self.tx is not None:
            try:
                self.tx.send(json.dumps([float(v), float(w)]).encode())
            except OSError as exc:
                self.last_error = f"SDK2 管道写入失败: {exc}"
        return text

    def stop(self):
        text = self.preview.stop()
        if self.tx is not None:
            try:
                self.tx.send(b"STOP")
            except OSError:
                pass
        return text

    def close(self):
        if self.tx is not None:
            try:
                self.tx.send(b"STOP")
            except OSError:
                pass
            self.tx.close()
            self.tx = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None


def drive():
    with socket.socket(fileno=0) as rx:
        robot = Go2Adapter.connect()
        last_err_code = 0
        try:
            while True:
                ready, _, _ = select([rx], [], [], 0.5)
                if not ready:
                    continue
                data = rx.recv(256)
                while data and select([rx], [], [], 0)[0]:
                    data = rx.recv(256)
                if not data:
                    return
                if data == b"STOP":
                    robot.stop()
                    continue
                v, w = json.loads(data)
                code = robot.follow(v, w)
                if code and code != last_err_code:
                    last_err_code = code
                    os.write(1, (json.dumps(dict(kind="error", text=f"Go2 SDK Move 返回错误码 {code}")) + "\n").encode())
                elif not code:
                    last_err_code = 0
        finally:
            robot.stop()


if __name__ == "__main__" and sys.argv[1:] == ["--drive"]:
    try:
        drive()
    except Exception as exc:
        os.write(1, (json.dumps(dict(kind="error", text=f"Go2 SDK 异常: {exc}")) + "\n").encode())
        sys.exit(1)
