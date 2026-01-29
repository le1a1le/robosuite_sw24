

# 复用你已有的 dual 采集逻辑：建议直接从 teleop_realman6.py 拷贝这些工具函数/类
# - RealsenseStream / setup_camera
# - precise_wait / spacebar_pressed / check_auto_stop / maybe_prompt_success
# - _compute_pose_delta / _compute_tcp_velocity / _compute_joint_velocity 等
#
# 这里为了简洁，只写“数据结构”和“保存”部分，你把这些工具从 teleop_realman6.py 复制过来即可。

# ====== 你需要从 teleop_realman6.py 复制以下函数/类（省略实现）======
# precise_wait, spacebar_pressed, check_auto_stop, maybe_prompt_success
# RealsenseStream, setup_camera
# _compute_pose_delta, _compute_tcp_velocity, _compute_joint_velocity
# ================================================================

# ... existing code from teleop_realman6.py ...

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import math
import os
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import cv2
import pyrealsense2 as rs

# 数据采集核心配置（基础参数）
COLLECTION_FREQUENCY = 5.0  # 采集频率：5Hz
JPEG_QUALITY = 90
MEDIA_SAVE_INTERVAL = 1.0  # 仅对磁盘写入图像的频率
# 数据采集相关配置
# 请根据实际情况修改这两个序列号
from serials import FRONT_CAMERA_SERIAL, LEFT_WRIST_CAMERA_SERIAL, RIGHT_WRIST_CAMERA_SERIAL
from realman_sdk import RM75
from gripper import GripperController  # 使用改造后的GripperController

# 力传感器相关常量
FORCE_AXES = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]  # 六维力传感器轴定义
FORCE_NOISE_THRESHOLD = 0.5  # 噪声过滤阈值（N/Nm）

SUCCESS_TRUE_VALUES = {"y", "yes", "true", "1"}
SUCCESS_FALSE_VALUES = {"n", "no", "false", "0"}

# ========== 相机型号适配配置（核心修改）==========
# D455 配置（原有）
D455_RGB_WIDTH = 424
D455_RGB_HEIGHT = 240
D455_COLOR_STREAM_FPS = 5  # D455 支持 424x240@5Hz
D455_DEPTH_WIDTH = 256
D455_DEPTH_HEIGHT = 144
D455_DEPTH_STREAM_FPS = 90

# D435i 配置（最小支持分辨率，适配 front 相机）
D435I_RGB_WIDTH = 424
D435I_RGB_HEIGHT = 240
D435I_COLOR_STREAM_FPS = 6  # D435i 最小支持 424x240@6Hz（不支持5Hz）
D435I_DEPTH_WIDTH = 256
D435I_DEPTH_HEIGHT = 144
D435I_DEPTH_STREAM_FPS = 90  # D435i 支持 256x144@90Hz

# 标记 D435i 序列号（front 相机）
D435I_SERIAL = FRONT_CAMERA_SERIAL  # 自动关联 front 相机序列号


# ==================== 键盘控制相关（仅保留必要功能，移除夹爪控制）====================
def check_key_pressed() -> Optional[str]:
    """检测键盘按键（仅保留空实现，夹爪控制移至独立脚本）"""
    return None  # 不再通过主程序控制夹爪


def precise_wait(deadline: float, slack_time: float = 0.001) -> None:
    """精确等待，确保采集频率稳定"""
    now = time.monotonic()
    remaining = deadline - now
    if remaining <= 0:
        return
    sleep_time = remaining - slack_time
    if sleep_time > 0:
        time.sleep(sleep_time)
    while time.monotonic() < deadline:
        pass


def _normalize_quaternion(quat: np.ndarray) -> np.ndarray:
    """归一化四元数，退化时返回单位四元数"""
    arr = np.asarray(quat, dtype=float).reshape(-1)
    if arr.size != 4:
        base = np.zeros(4, dtype=float)
        base[-1] = 1.0
        return base
    norm = np.linalg.norm(arr)
    if norm <= 1e-9:
        base = np.zeros(4, dtype=float)
        base[-1] = 1.0
        return base
    return arr / norm


def _quat_conjugate(quat: np.ndarray) -> np.ndarray:
    q = _normalize_quaternion(quat)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = _normalize_quaternion(q1)
    x2, y2, z2, w2 = _normalize_quaternion(q2)
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    return _normalize_quaternion(np.array([x, y, z, w], dtype=float))


def _quat_to_rotvec(quat: np.ndarray) -> np.ndarray:
    q = _normalize_quaternion(quat)
    xyz = q[:3]
    w = float(np.clip(q[3], -1.0, 1.0))
    norm_xyz = np.linalg.norm(xyz)
    if norm_xyz <= 1e-9:
        return np.zeros(3, dtype=float)
    angle = 2.0 * math.atan2(norm_xyz, w)
    if angle > math.pi:
        angle -= 2.0 * math.pi
    axis = xyz / norm_xyz
    return axis * angle


def _compute_pose_delta(
    current_pose: np.ndarray, previous_pose: Optional[np.ndarray]
) -> np.ndarray:
    if previous_pose is None:
        delta = np.zeros(7, dtype=float)
        delta[-1] = 1.0
        return delta
    current = np.asarray(current_pose, dtype=float).reshape(-1)
    previous = np.asarray(previous_pose, dtype=float).reshape(-1)
    if current.size < 7 or previous.size < 7:
        delta = np.zeros(7, dtype=float)
        delta[-1] = 1.0
        return delta
    delta_pos = current[:3] - previous[:3]
    q_current = _normalize_quaternion(current[3:7])
    q_prev = _normalize_quaternion(previous[3:7])
    delta_quat = _quat_multiply(q_current, _quat_conjugate(q_prev))
    return np.concatenate([delta_pos, delta_quat])


def _compute_joint_velocity(
    current: np.ndarray, previous: Optional[np.ndarray], dt_seconds: float
) -> np.ndarray:
    if previous is None or dt_seconds <= 0:
        return np.zeros_like(current)
    return (current - previous) / max(dt_seconds, 1e-5)


def _compute_tcp_velocity(delta_pose: np.ndarray, dt_seconds: float) -> np.ndarray:
    if dt_seconds <= 0:
        return np.zeros(6, dtype=float)
    arr = np.asarray(delta_pose, dtype=float).reshape(-1)
    if arr.size < 7:
        return np.zeros(6, dtype=float)
    linear = arr[:3] / max(dt_seconds, 1e-5)
    rot_vec = _quat_to_rotvec(arr[3:7])
    angular = rot_vec / max(dt_seconds, 1e-5)
    return np.concatenate([linear, angular])


def enable_cbreak_mode() -> Optional[Tuple[int, Any]]:
    if os.name == "nt":
        return None
    if not sys.stdin.isatty():
        return None
    import termios
    import tty
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    return fd, old_settings


def restore_terminal_mode(token: Optional[Tuple[int, Any]]) -> None:
    if token is None or os.name == "nt":
        return
    import termios
    fd, old_settings = token
    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def spacebar_pressed() -> bool:
    if os.name == "nt":
        import msvcrt
        pressed = False
        while msvcrt.kbhit():
            key = msvcrt.getch()
            if key == b" ":
                pressed = True
        return pressed
    if not sys.stdin.isatty():
        return False
    import select
    readable, _, _ = select.select([sys.stdin], [], [], 0)
    for stream in readable:
        char = stream.read(1)
        if char == " ":
            return True
    return False


def check_auto_stop(args: argparse.Namespace, steps: int, start_time: float) -> Optional[str]:
    if args.max_steps is not None and steps >= args.max_steps:
        return "达到 max_steps 限制，自动停止采集。"
    if args.duration is not None and (time.monotonic() - start_time) >= args.duration:
        return "达到 duration 限制，自动停止采集。"
    return None


def build_episode_dict(
    args: argparse.Namespace, session_id: str, episode_index: int, episode_dir: Path
) -> Dict[str, Any]:
    """构建数据字典（记录图像保存路径）"""
    # 动态获取相机配置（适配 D455/D435i）
    def get_cam_config(serial: str):
        if serial == D435I_SERIAL:
            return {
                "rgb_resolution": f"{D435I_RGB_WIDTH}x{D435I_RGB_HEIGHT}",
                "rgb_stream_fps": D435I_COLOR_STREAM_FPS,
                "depth_resolution": f"{D435I_DEPTH_WIDTH}x{D435I_DEPTH_HEIGHT}",
                "depth_stream_fps": D435I_DEPTH_STREAM_FPS,
            }
        else:
            return {
                "rgb_resolution": f"{D455_RGB_WIDTH}x{D455_RGB_HEIGHT}",
                "rgb_stream_fps": D455_COLOR_STREAM_FPS,
                "depth_resolution": f"{D455_DEPTH_WIDTH}x{D455_DEPTH_HEIGHT}",
                "depth_stream_fps": D455_DEPTH_STREAM_FPS,
            }
    
    front_config = get_cam_config(args.front_serial)
    left_config = get_cam_config(args.left_wrist_serial)
    right_config = get_cam_config(args.right_wrist_serial)

    return {
        "timestamp": [],
        "observations": [],
        "actions": [],
        "success": args.success,
        "metadata": {
            "args": vars(args),
            "session_id": session_id,
            "episode_index": episode_index,
            "episode_dir": str(episode_dir),
            "created_at": datetime.now().isoformat(),
            "front_serial": args.front_serial,
            "left_wrist_serial": args.left_wrist_serial,
            "right_wrist_serial": args.right_wrist_serial,
            "gripper_open_threshold": args.gripper_open_threshold,
            "collection_frequency": COLLECTION_FREQUENCY,
            # 分别记录各相机配置
            "front_cam_config": front_config,
            "left_wrist_cam_config": left_config,
            "right_wrist_cam_config": right_config,
            "media_save_interval": MEDIA_SAVE_INTERVAL,
            "action_format": {
                "representation": "delta_tcp_pose",
                "components": ["dx", "dy", "dz", "dqx", "dqy", "dqz", "dqw"],
                "order": ["left", "right"],
            },
            "observation_extras": {
                "tcp_velocity": {
                    "components": ["vx", "vy", "vz", "wx", "wy", "wz"],
                    "units": {
                        "linear": "m/s",
                        "angular": "rad/s",
                    },
                    "order": ["left", "right"],
                }
            },
            "left_robot_ip": args.left_robot_ip,
            "right_robot_ip": args.right_robot_ip,
            "left_robot_port": args.left_robot_port,
            "right_robot_port": args.right_robot_port,
        },
    }


def setup_camera(serial: str) -> Optional[RealsenseStream]:
    """初始化相机（根据序列号自动适配 D455/D435i 配置）"""
    if not serial:
        return None
    try:
        # 判断是否为 D435i（front 相机）
        is_d435i = (serial == D435I_SERIAL)
        stream = RealsenseStream(
            serial=serial,
            is_d435i=is_d435i,
        )
        # 打印初始化成功信息（显示实际使用的配置）
        cam_type = "D435i (front)" if is_d435i else "D455"
        print(
            f"✅ 相机[{serial}] 初始化成功（{cam_type} | "
            f"RGB {stream.rgb_width}x{stream.rgb_height}@{stream.color_fps}Hz, "
            f"Depth {stream.depth_width}x{stream.depth_height}@{stream.depth_fps}Hz）"
        )
        return stream
    except Exception as e:
        print(f"❌ 相机[{serial}] 初始化失败: {e}")
        return None


def str2bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in SUCCESS_TRUE_VALUES:
        return True
    if lowered in SUCCESS_FALSE_VALUES:
        return False
    raise argparse.ArgumentTypeError(f"无法解析布尔值: {value}")


def maybe_prompt_success(initial: Optional[bool]) -> Optional[bool]:
    if initial is not None:
        return initial
    try:
        response = input("此次采集是否成功? (y/n/回车跳过): ").strip().lower()
    except EOFError:
        return None
    if not response:
        return None
    if response in SUCCESS_TRUE_VALUES:
        return True
    if response in SUCCESS_FALSE_VALUES:
        return False
    print("未能解析输入，保持 success=None。")
    return None


# ==================== RealSense相机采集修复（核心修改）====================
class RealsenseStream:
    """RealSense RGBD 采集封装（支持 D455/D435i 型号适配）"""

    def __init__(
        self,
        serial: str,
        is_d435i: bool = False,
    ):
        self.serial = serial
        self.is_d435i = is_d435i
        self.pipeline = rs.pipeline()
        self.config = rs.config()

        # 根据相机型号加载对应配置
        if self.is_d435i:
            # D435i 最小分辨率配置
            self.rgb_width = D435I_RGB_WIDTH
            self.rgb_height = D435I_RGB_HEIGHT
            self.color_fps = D435I_COLOR_STREAM_FPS
            self.depth_width = D435I_DEPTH_WIDTH
            self.depth_height = D435I_DEPTH_HEIGHT
            self.depth_fps = D435I_DEPTH_STREAM_FPS
        else:
            # D455 原有配置
            self.rgb_width = D455_RGB_WIDTH
            self.rgb_height = D455_RGB_HEIGHT
            self.color_fps = D455_COLOR_STREAM_FPS
            self.depth_width = D455_DEPTH_WIDTH
            self.depth_height = D455_DEPTH_HEIGHT
            self.depth_fps = D455_DEPTH_STREAM_FPS

        # 配置并启动相机
        self.config.enable_device(serial)
        self.config.enable_stream(
            rs.stream.color,
            self.rgb_width,
            self.rgb_height,
            rs.format.bgr8,
            self.color_fps,
        )
        self.config.enable_stream(
            rs.stream.depth,
            self.depth_width,
            self.depth_height,
            rs.format.z16,
            self.depth_fps,
        )

        # 启动流水线（添加异常捕获，确保配置兼容）
        try:
            profile = self.pipeline.start(self.config)
        except rs.error as e:
            print(f"⚠ 相机[{serial}] 配置失败，尝试自动降级兼容配置: {e}")
            # 自动降级为最基础兼容配置
            self.config = rs.config()
            self.config.enable_device(serial)
            self.config.enable_stream(rs.stream.color, 424, 240, rs.format.bgr8, 30)
            self.config.enable_stream(rs.stream.depth, 256, 144, rs.format.z16, 90)
            profile = self.pipeline.start(self.config)
            # 更新为实际使用的配置
            color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
            depth_profile = profile.get_stream(rs.stream.depth).as_video_stream_profile()
            self.rgb_width, self.rgb_height, self.color_fps = color_profile.width(), color_profile.height(), color_profile.fps()
            self.depth_width, self.depth_height, self.depth_fps = depth_profile.width(), depth_profile.height(), depth_profile.fps()

        # 获取深度缩放因子
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        print(
            f"📷 相机[{serial}] 深度缩放因子: {self.depth_scale:.6f} "
            f"(1单位 = {self.depth_scale*1000:.2f}mm)"
        )

        # 允许相机预热
        time.sleep(1.0)

    def capture(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        采集单帧 RGB-D 图像。
        Returns:
            rgb: (RGB_HEIGHT, RGB_WIDTH, 3) BGR 图像（uint8）
            depth: (DEPTH_HEIGHT, DEPTH_WIDTH) 深度图（float32，单位：m）
        """
        frames = self.pipeline.wait_for_frames(timeout_ms=200)

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            raise RuntimeError(f"相机[{self.serial}] 采集帧失败（RGB或深度帧为空）")

        color_img = np.asanyarray(color_frame.get_data()).copy()
        depth_raw = np.asanyarray(depth_frame.get_data()).copy()

        depth_meters = depth_raw.astype(np.float32) * self.depth_scale

        # 将无效深度（0）统一为 0 米，避免 NaN
        depth_meters[depth_raw == 0] = 0.0

        return color_img, depth_meters

    def stop(self) -> None:
        self.pipeline.stop()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Realman 双臂 teleop 采集（结构类似 io.py，actions=16D）")
    p.add_argument("--task", type=str, required=True)
    p.add_argument("--controller", type=str, default="diffik", choices=["osc", "diffik"])
    p.add_argument("--domain", type=str, default="real", choices=["sim", "real", "distillation"])
    p.add_argument("--demo_source", type=str, default="teleop", choices=["scripted", "rollout", "teleop", "augmentation"])
    p.add_argument("--randomness", type=str, default="low", choices=["low", "low_perturb", "med", "med_perturb", "high", "high_perturb"])
    p.add_argument("--success", type=lambda x: x.strip().lower() in ("y","yes","true","1"), default=None)

    p.add_argument("--data_dir_raw", type=str, default=None)

    # 机器人/夹爪
    p.add_argument("--left_robot_ip", type=str, default="192.168.1.18")
    p.add_argument("--right_robot_ip", type=str, default="192.168.1.19")
    p.add_argument("--left_robot_port", type=int, default=8080)
    p.add_argument("--right_robot_port", type=int, default=8080)

    p.add_argument("--left_gripper_port", type=str, default="/dev/ttyUSB2")
    p.add_argument("--right_gripper_port", type=str, default="/dev/ttyUSB3")
    p.add_argument("--gripper_open_threshold", type=float, default=0.5)

    # 相机（沿用：front + left_wrist 作为 color_image2 + color_image1；可选记录 right_wrist 进 metadata）
    p.add_argument("--front_serial", type=str, default=FRONT_CAMERA_SERIAL)
    p.add_argument("--left_wrist_serial", type=str, default=LEFT_WRIST_CAMERA_SERIAL)
    p.add_argument("--right_wrist_serial", type=str, default=RIGHT_WRIST_CAMERA_SERIAL)
    p.add_argument("--disable_front_cam", action="store_true")
    p.add_argument("--disable_left_wrist_cam", action="store_true")
    p.add_argument("--disable_right_wrist_cam", action="store_true")

    # 采集控制
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--log_every", type=int, default=5)

    return p.parse_args()


def _save_dual_raw_pkl(args: argparse.Namespace, traj: Dict[str, Any], success: bool) -> Path:
    demo_outcome = "success" if success else "failure"
    raw_root = Path(args.data_dir_raw) if args.data_dir_raw else Path(os.environ["DATA_DIR_RAW"])
    out_dir = raw_root / "raw" / args.controller / args.domain / args.task / args.demo_source / args.randomness / demo_outcome
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pkl = out_dir / f"{datetime.now().strftime('%Y-%m-%dT%H:%M:%S.%f')}.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(traj, f)
    return out_pkl


def main() -> None:
    args = parse_args()
    dt = 1.0 / 5.0  # 5Hz

    left_robot = RM75(ip=args.left_robot_ip, port=args.left_robot_port)
    right_robot = RM75(ip=args.right_robot_ip, port=args.right_robot_port)

    left_gripper = GripperController(args.left_gripper_port)
    right_gripper = GripperController(args.right_gripper_port)
    left_gripper.connect()
    right_gripper.connect()

    front_stream = None if args.disable_front_cam else setup_camera(args.front_serial)
    left_wrist_stream = None if args.disable_left_wrist_cam else setup_camera(args.left_wrist_serial)
    right_wrist_stream = None if args.disable_right_wrist_cam else setup_camera(args.right_wrist_serial)

    try:
        episode_idx = 0
        while True:
            cmd = input(f"\n📝 回车开始采集（第 {episode_idx+1} 条），输入 q 退出: ").strip().lower()
            if cmd == "q":
                break
            if cmd != "":
                continue

            episode_idx += 1
            t_start = time.monotonic()
            steps = 0

            observations: list[Dict[str, Any]] = []
            actions: list[np.ndarray] = []
            rewards: list[float] = []

            prev_left_tcp = None
            prev_right_tcp = None
            prev_left_joint = None
            prev_right_joint = None
            prev_time = None
            prev_obs = None

            print("📥 双臂采集中...按空格停止。")
            while True:
                sample_time = time.time()
                dt_vel = None if prev_time is None else sample_time - prev_time

                left_j = np.asarray(left_robot.get_joint_positions(), dtype=float)
                right_j = np.asarray(right_robot.get_joint_positions(), dtype=float)
                left_tcp = np.asarray(left_robot.get_ee_pose(), dtype=float)
                right_tcp = np.asarray(right_robot.get_ee_pose(), dtype=float)

                if dt_vel is not None and dt_vel > 0:
                    left_jv = _compute_joint_velocity(left_j, prev_left_joint, dt_vel)
                    right_jv = _compute_joint_velocity(right_j, prev_right_joint, dt_vel)
                else:
                    left_jv = np.zeros_like(left_j)
                    right_jv = np.zeros_like(right_j)

                left_delta_7 = _compute_pose_delta(left_tcp, prev_left_tcp)
                right_delta_7 = _compute_pose_delta(right_tcp, prev_right_tcp)

                if dt_vel is not None and dt_vel > 0:
                    left_tcp_vel = _compute_tcp_velocity(left_delta_7, dt_vel)
                    right_tcp_vel = _compute_tcp_velocity(right_delta_7, dt_vel)
                else:
                    left_tcp_vel = np.zeros(6, dtype=float)
                    right_tcp_vel = np.zeros(6, dtype=float)

                prev_time = sample_time

                left_width = float(left_gripper.get_position() / 100.0)
                right_width = float(right_gripper.get_position() / 100.0)

                front_rgb = left_wrist_rgb = right_wrist_rgb = None
                if front_stream is not None:
                    front_rgb, _ = front_stream.capture()
                if left_wrist_stream is not None:
                    left_wrist_rgb, _ = left_wrist_stream.capture()
                if right_wrist_stream is not None:
                    right_wrist_rgb, _ = right_wrist_stream.capture()

                if front_rgb is None or left_wrist_rgb is None:
                    raise RuntimeError("双臂脚本默认要求 front + left_wrist 两路相机启用（用于 color_image2 + color_image1）")

                color_image1 = cv2.cvtColor(left_wrist_rgb, cv2.COLOR_BGR2RGB)
                color_image2 = cv2.cvtColor(front_rgb, cv2.COLOR_BGR2RGB)

                curr_obs = {
                    "robot_state": {
                        "left": {
                            "tcp_pose": left_tcp.astype(np.float32),
                            "tcp_velocity": left_tcp_vel.astype(np.float32),
                            "joint_positions": left_j.astype(np.float32),
                            "joint_velocities": left_jv.astype(np.float32),
                            "gripper_width": float(left_width),
                        },
                        "right": {
                            "tcp_pose": right_tcp.astype(np.float32),
                            "tcp_velocity": right_tcp_vel.astype(np.float32),
                            "joint_positions": right_j.astype(np.float32),
                            "joint_velocities": right_jv.astype(np.float32),
                            "gripper_width": float(right_width),
                        },
                        # 可选：把右腕相机也塞进 state 或 metadata（方便你后面写 dataset）
                        "right_wrist_rgb": None if right_wrist_rgb is None else cv2.cvtColor(right_wrist_rgb, cv2.COLOR_BGR2RGB),
                    },
                    "color_image1": color_image1.astype(np.uint8),
                    "color_image2": color_image2.astype(np.uint8),
                    "parts_poses": np.zeros((0,), dtype=np.float32),
                }

                if prev_left_tcp is not None and prev_right_tcp is not None and prev_obs is not None:
                    gl = 1.0 if left_width >= args.gripper_open_threshold else -1.0
                    gr = 1.0 if right_width >= args.gripper_open_threshold else -1.0
                    left8 = np.concatenate([left_delta_7[:3], left_delta_7[3:7], [gl]]).astype(np.float32)
                    right8 = np.concatenate([right_delta_7[:3], right_delta_7[3:7], [gr]]).astype(np.float32)
                    action16 = np.concatenate([left8, right8], axis=0).astype(np.float32)

                    observations.append(prev_obs)
                    actions.append(action16)
                    rewards.append(0.0)

                prev_left_tcp = left_tcp
                prev_right_tcp = right_tcp
                prev_left_joint = left_j
                prev_right_joint = right_j
                prev_obs = curr_obs
                steps += 1

                if steps % max(1, args.log_every) == 0:
                    print(f"[{steps:05d}] LΔp={np.round(left_delta_7[:3],4)} RΔp={np.round(right_delta_7[:3],4)}")

                stop_reason = check_auto_stop(args, steps, t_start)
                if stop_reason:
                    print(stop_reason)
                    break
                if spacebar_pressed():
                    print("检测到空格，停止采集。")
                    break

                deadline = t_start + steps * dt
                precise_wait(deadline)

            if prev_obs is None or len(actions) == 0:
                print("⚠ 本条数据不足（action=0），跳过。")
                continue
            observations.append(prev_obs)

            success = maybe_prompt_success(None)
            if success is None:
                print("⚠ success=None，本条跳过。")
                continue

            traj = {
                "observations": observations,
                "actions": np.stack(actions, axis=0).tolist(),   # (T,16)
                "rewards": rewards,
                "skills": [0] * len(actions),
                "success": bool(success),
                "task": args.task,
                "action_type": "delta_dual_16d",
                "error": False,
                "error_description": "",
            }

            out_pkl = _save_dual_raw_pkl(args, traj, bool(success))
            print(f"✅ 写入 dual raw pkl: {out_pkl}")

    finally:
        try:
            if front_stream is not None:
                front_stream.stop()
            if left_wrist_stream is not None:
                left_wrist_stream.stop()
            if right_wrist_stream is not None:
                right_wrist_stream.stop()
        except Exception:
            pass
        try:
            left_gripper.disconnect()
            right_gripper.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()