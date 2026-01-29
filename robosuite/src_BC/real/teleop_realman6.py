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


# ==================== 核心采集函数（双臂 + 末端姿态增量）====================
def collect_dual_episode(
    args: argparse.Namespace,
    episode: Dict[str, Any],
    episode_dir: Path,
    left_robot: RM75,
    right_robot: RM75,
    left_gripper: GripperController,
    right_gripper: GripperController,
    front_stream: Optional[RealsenseStream],
    left_wrist_stream: Optional[RealsenseStream],
    right_wrist_stream: Optional[RealsenseStream],
    dt: float,
) -> int:
    """采集单轮数据（双臂 + 末端姿态增量 + 文件夹打包）"""
    # 创建相机数据保存目录
    front_rgb_dir = episode_dir / "front_rgb"
    front_depth_dir = episode_dir / "front_depth"
    left_wrist_rgb_dir = episode_dir / "left_wrist_rgb"
    left_wrist_depth_dir = episode_dir / "left_wrist_depth"
    right_wrist_rgb_dir = episode_dir / "right_wrist_rgb"
    right_wrist_depth_dir = episode_dir / "right_wrist_depth"

    for dir_path in [
        front_rgb_dir, front_depth_dir,
        left_wrist_rgb_dir, left_wrist_depth_dir,
        right_wrist_rgb_dir, right_wrist_depth_dir
    ]:
        dir_path.mkdir(exist_ok=True, parents=True)

    prev_left_joints = None
    prev_right_joints = None
    prev_left_tcp = None
    prev_right_tcp = None
    prev_time = None
    t_start = time.monotonic()
    steps = 0
    term_token = enable_cbreak_mode()
    last_media_save_time = -np.inf
    saved_media_frames = 0

    try:
        print(f"\n📥 采集中（保存至：{episode_dir}）...按空格停止当前轮数据采集。")
        while True:
            sample_time = time.time()
            frame_idx = steps

            left_joints = np.asarray(left_robot.get_joint_positions(), dtype=float)
            right_joints = np.asarray(right_robot.get_joint_positions(), dtype=float)
            left_tcp = np.asarray(left_robot.get_ee_pose(), dtype=float)
            right_tcp = np.asarray(right_robot.get_ee_pose(), dtype=float)

            dt_vel = None if prev_time is None else sample_time - prev_time
            has_valid_dt = dt_vel is not None and dt_vel > 0
            if has_valid_dt:
                left_vel = _compute_joint_velocity(left_joints, prev_left_joints, dt_vel)
                right_vel = _compute_joint_velocity(right_joints, prev_right_joints, dt_vel)
            else:
                left_vel = np.zeros_like(left_joints)
                right_vel = np.zeros_like(right_joints)

            left_delta_pose = _compute_pose_delta(left_tcp, prev_left_tcp)
            right_delta_pose = _compute_pose_delta(right_tcp, prev_right_tcp)
            if has_valid_dt:
                left_tcp_vel = _compute_tcp_velocity(left_delta_pose, dt_vel)
                right_tcp_vel = _compute_tcp_velocity(right_delta_pose, dt_vel)
            else:
                left_tcp_vel = np.zeros(6, dtype=float)
                right_tcp_vel = np.zeros(6, dtype=float)
            prev_left_tcp = left_tcp
            prev_right_tcp = right_tcp
            prev_left_joints = left_joints
            prev_right_joints = right_joints
            prev_time = sample_time

            # 关键修改：使用 GripperController 的状态读取函数
            left_gripper_state = {
                "width": left_gripper.get_position() / 100.0,  # 位置0-100 → 归一化到0-1
                "torque": left_gripper.get_torque(),
                "command_complete": left_gripper.is_command_complete()
            }
            right_gripper_state = {
                "width": right_gripper.get_position() / 100.0,  # 位置0-100 → 归一化到0-1
                "torque": right_gripper.get_torque(),
                "command_complete": right_gripper.is_command_complete()
            }
            left_force = left_robot.get_force_sensor().tolist()
            right_force = right_robot.get_force_sensor().tolist()
            left_width = left_gripper_state["width"]  # 已归一化（0-1）
            right_width = right_gripper_state["width"]  # 已归一化（0-1）

            # 初始化相机数据
            front_rgb = front_depth = None
            left_wrist_rgb = left_wrist_depth = None
            right_wrist_rgb = right_wrist_depth = None
            
            # 初始化路径变量
            front_rgb_path = front_depth_path = None
            left_wrist_rgb_path = left_wrist_depth_path = None
            right_wrist_rgb_path = right_wrist_depth_path = None

            should_save_media = (sample_time - last_media_save_time) >= MEDIA_SAVE_INTERVAL
            media_frame_tag = f"{saved_media_frames:04d}" if should_save_media else None
            media_saved_this_tick = False

            if should_save_media:
                last_media_save_time = sample_time

            # 采集外部相机数据（D435i）
            if front_stream is not None:
                try:
                    front_rgb, front_depth = front_stream.capture()
                    if should_save_media and media_frame_tag is not None:
                        front_rgb_path = str(front_rgb_dir / f"frame_{media_frame_tag}.jpg")
                        cv2.imwrite(
                            front_rgb_path,
                            front_rgb,
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                        )
                        front_depth_path = str(front_depth_dir / f"frame_{media_frame_tag}.npy")
                        np.save(front_depth_path, front_depth)
                        media_saved_this_tick = True
                except Exception as e:
                    print(f"⚠ 外部相机（D435i）采集失败（帧{frame_idx}）: {e}")

            # 采集左手腕相机数据（D455）
            if left_wrist_stream is not None:
                try:
                    left_wrist_rgb, left_wrist_depth = left_wrist_stream.capture()
                    if should_save_media and media_frame_tag is not None:
                        left_wrist_rgb_path = str(left_wrist_rgb_dir / f"frame_{media_frame_tag}.jpg")
                        cv2.imwrite(
                            left_wrist_rgb_path,
                            left_wrist_rgb,
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                        )
                        left_wrist_depth_path = str(left_wrist_depth_dir / f"frame_{media_frame_tag}.npy")
                        np.save(left_wrist_depth_path, left_wrist_depth)
                        media_saved_this_tick = True
                except Exception as e:
                    print(f"⚠ 左手腕相机（D455）采集失败（帧{frame_idx}）: {e}")

            # 采集右手腕相机数据（D455）
            if right_wrist_stream is not None:
                try:
                    right_wrist_rgb, right_wrist_depth = right_wrist_stream.capture()
                    if should_save_media and media_frame_tag is not None:
                        right_wrist_rgb_path = str(right_wrist_rgb_dir / f"frame_{media_frame_tag}.jpg")
                        cv2.imwrite(
                            right_wrist_rgb_path,
                            right_wrist_rgb,
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                        )
                        right_wrist_depth_path = str(right_wrist_depth_dir / f"frame_{media_frame_tag}.npy")
                        np.save(right_wrist_depth_path, right_wrist_depth)
                        media_saved_this_tick = True
                except Exception as e:
                    print(f"⚠ 右手腕相机（D455）采集失败（帧{frame_idx}）: {e}")

            if should_save_media and media_saved_this_tick:
                saved_media_frames += 1

            # 保存观测数据
            episode["timestamp"].append(sample_time)
            episode["observations"].append(
                {
                    "left": {
                        "tcp_pose": left_tcp.tolist(),
                        "joint_positions": left_joints.tolist(),
                        "joint_velocities": left_vel.tolist(),
                        "tcp_velocity": left_tcp_vel.tolist(),
                        "gripper_state": left_gripper_state,
                        "force_sensor": left_force,
                    },
                    "right": {
                        "tcp_pose": right_tcp.tolist(),
                        "joint_positions": right_joints.tolist(),
                        "joint_velocities": right_vel.tolist(),
                        "tcp_velocity": right_tcp_vel.tolist(),
                        "gripper_state": right_gripper_state,
                        "force_sensor": right_force,
                    },
                    "front_rgb": front_rgb,
                    "front_depth": front_depth,
                    "left_wrist_rgb": left_wrist_rgb,
                    "left_wrist_depth": left_wrist_depth,
                    "right_wrist_rgb": right_wrist_rgb,
                    "right_wrist_depth": right_wrist_depth,
                    "front_rgb_path": front_rgb_path,
                    "front_depth_path": front_depth_path,
                    "left_wrist_rgb_path": left_wrist_rgb_path,
                    "left_wrist_depth_path": left_wrist_depth_path,
                    "right_wrist_rgb_path": right_wrist_rgb_path,
                    "right_wrist_depth_path": right_wrist_depth_path,
                }
            )
            episode["actions"].append(
                {
                    "left": {
                        "delta_position": left_delta_pose[:3].tolist(),
                        "delta_quaternion": left_delta_pose[3:].tolist(),
                        "gripper": (
                            "open" if left_width >= args.gripper_open_threshold else "close"
                        ),
                    },
                    "right": {
                        "delta_position": right_delta_pose[:3].tolist(),
                        "delta_quaternion": right_delta_pose[3:].tolist(),
                        "gripper": (
                            "open" if right_width >= args.gripper_open_threshold else "close"
                        ),
                    },
                }
            )
            steps += 1

            if steps % max(1, args.log_every) == 0:
                left_pos = np.round(left_tcp[:3], 3)
                right_pos = np.round(right_tcp[:3], 3)
                print(
                    f"[{steps:05d}] "
                    f"左TCP={left_pos} Δp={np.round(left_delta_pose[:3], 4)} 夹爪位置={left_width:.2f} "
                    f"| 右TCP={right_pos} Δp={np.round(right_delta_pose[:3], 4)} 夹爪位置={right_width:.2f} "
                    f"| front_frame={frame_idx:04d}"
                )

            # 移除：主程序不再控制夹爪，仅读取状态

            stop_reason = check_auto_stop(args, steps, t_start)
            if stop_reason:
                print(stop_reason)
                break
            if spacebar_pressed():
                print("检测到空格，停止采集。")
                break

            deadline = t_start + steps * dt
            precise_wait(deadline)

    finally:
        restore_terminal_mode(term_token)
    return steps


# ==================== 主程序 ====================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="5Hz RGB-D采集+文件夹打包程序（夹爪控制独立）")
    
    # 夹爪配置参数（仅用于连接和状态读取）
    parser.add_argument("--left_gripper_port", type=str, default="/dev/ttyUSB2", help="左夹爪串口端口")
    parser.add_argument("--right_gripper_port", type=str, default="/dev/ttyUSB3", help="右夹爪串口端口")
    parser.add_argument("--gripper_baudrate", type=int, default=115200, help="夹爪波特率")
    parser.add_argument("--gripper_force", type=int, default=100, help="夹爪初始力度 0~100")
    
    # 数据采集参数
    parser.add_argument("--root_save_dir", default="/home/ubuntu22/data_collect_zyl/demo_data", help="数据保存根目录")
    parser.add_argument("--duration", type=float, default=None, help="采集时长上限 (秒)")
    parser.add_argument("--max_steps", type=int, default=None, help="最大采集步数（5Hz下1秒=5步）")
    parser.add_argument("--left_robot_ip", type=str, default="192.168.1.18", help="左机械臂IP")
    parser.add_argument("--right_robot_ip", type=str, default="192.168.1.19", help="右机械臂IP")
    parser.add_argument("--left_robot_port", type=int, default=8080, help="左机械臂端口")
    parser.add_argument("--right_robot_port", type=int, default=8080, help="右机械臂端口")
    parser.add_argument("--front_serial", type=str, default=FRONT_CAMERA_SERIAL, help="外部相机序列号")
    parser.add_argument("--left_wrist_serial", type=str, default=LEFT_WRIST_CAMERA_SERIAL, help="左手腕相机序列号")
    parser.add_argument("--right_wrist_serial", type=str, default=RIGHT_WRIST_CAMERA_SERIAL, help="右手腕相机序列号")
    parser.add_argument("--disable_front_cam", action="store_true", help="禁用外部相机")
    parser.add_argument("--disable_left_wrist_cam", action="store_true", help="禁用左手腕相机")
    parser.add_argument("--disable_right_wrist_cam", action="store_true", help="禁用右手腕相机")
    parser.add_argument("--log_every", type=int, default=5, help="日志输出间隔（步数，5Hz下每步0.2秒）")
    parser.add_argument("--gripper_open_threshold", type=float, default=0.5, help="夹爪开关阈值 (0~1)")
    parser.add_argument("--success", type=str2bool, default=None, help="采集是否成功（true/false）")
     # ========== 下面是新增：BC 导出相关 ==========
    parser.add_argument("--task", type=str, required=True, help="任务名（用于 DATA_DIR_RAW/raw/.../task/... 路径）")
    parser.add_argument("--controller", type=str, default="diffik", choices=["osc", "diffik"], help="用于 raw 路径组织")
    parser.add_argument("--domain", type=str, default="real", choices=["sim", "real", "distillation"], help="用于 raw 路径组织")
    parser.add_argument("--demo_source", type=str, default="teleop", choices=["scripted", "rollout", "teleop", "augmentation"], help="用于 raw 路径组织")
    parser.add_argument("--randomness", type=str, default="low", choices=["low", "low_perturb", "med", "med_perturb", "high", "high_perturb"], help="用于 raw 路径组织")
    parser.add_argument("--export_bc_pkl", action="store_true", help="额外导出一个 process_pickles.py 可直接读取的 pkl")
    parser.add_argument("--data_dir_raw", type=str, default=None, help="覆盖 DATA_DIR_RAW（不传则读环境变量 DATA_DIR_RAW）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dt = 1.0 / COLLECTION_FREQUENCY  # 5Hz → 每0.2秒采集一帧

    # 打印程序信息
    print("=" * 70)
    print("      5Hz RGB-D采集+文件夹打包程序 v1.0（夹爪控制独立版）")
    print("=" * 70)
    print("📌 核心配置:")
    print(f"   采集频率: {COLLECTION_FREQUENCY}Hz（每{dt:.2f}秒一帧）")
    print(f"📌 相机配置:")
    print(f"   Front相机（D435i）: RGB {D435I_RGB_WIDTH}x{D435I_RGB_HEIGHT}@{D435I_COLOR_STREAM_FPS}Hz | Depth {D435I_DEPTH_WIDTH}x{D435I_DEPTH_HEIGHT}@{D435I_DEPTH_STREAM_FPS}Hz")
    print(f"   Wrist相机（D455）: RGB {D455_RGB_WIDTH}x{D455_RGB_HEIGHT}@{D455_COLOR_STREAM_FPS}Hz | Depth {D455_DEPTH_WIDTH}x{D455_DEPTH_HEIGHT}@{D455_DEPTH_STREAM_FPS}Hz")
    print(f"   数据保存根目录: {args.root_save_dir}")
    print(f"📌 硬件配置:")
    print(f"   左夹爪: 端口={args.left_gripper_port}, 波特率={args.gripper_baudrate}, 初始力度={args.gripper_force}")
    print(f"   右夹爪: 端口={args.right_gripper_port}, 波特率={args.gripper_baudrate}, 初始力度={args.gripper_force}")
    print("📌 机械臂配置:")
    print(
        f"   左机械臂: IP={args.left_robot_ip}, 端口={args.left_robot_port} | "
        f"右机械臂: IP={args.right_robot_ip}, 端口={args.right_robot_port}"
    )
    print(f"   外部相机: {'禁用' if args.disable_front_cam else f'启用（序列号：{args.front_serial}，D435i）'}")
    print(f"   左手腕相机: {'禁用' if args.disable_left_wrist_cam else f'启用（序列号：{args.left_wrist_serial}，D455）'}")
    print(f"   右手腕相机: {'禁用' if args.disable_right_wrist_cam else f'启用（序列号：{args.right_wrist_serial}，D455）'}")
    print("=" * 70)
    print("⚠️  注意：夹爪控制已移至独立脚本（gripper_control.py）")
    print("⚠️  请先启动夹爪控制脚本，再启动本采集程序")
    print("=" * 70)

    # ==================== 初始化核心组件 ====================
    # 1. 初始化双夹爪（仅用于状态读取，不控制）
    print("\n🔌 正在连接夹爪（仅读取状态）...")
    left_gripper = GripperController(
        port=args.left_gripper_port,
        baudrate=args.gripper_baudrate
    )
    right_gripper = GripperController(
        port=args.right_gripper_port,
        baudrate=args.gripper_baudrate
    )
    
    try:
        left_connected = left_gripper.connect()
        right_connected = right_gripper.connect()
        # 初始力度设置（可选，也可在独立控制脚本中设置）
        left_gripper.set_force(args.gripper_force)
        right_gripper.set_force(args.gripper_force)
    except Exception as e:
        print(f"❌ 夹爪连接失败: {e}")
        return

    if not left_connected and not right_connected:
        print("❌ 两个夹爪都连接失败，程序退出")
        return
    print(f"✅ 夹爪状态读取初始化完成（左：{left_connected}，右：{right_connected}）")

    # 2. 初始化机械臂
    print("\n🤖 正在连接机械臂...")
    left_robot: Optional[RM75] = None
    right_robot: Optional[RM75] = None
    try:
        left_robot = RM75(ip=args.left_robot_ip, port=args.left_robot_port)
        print(f"✅ 左机械臂连接成功 ({args.left_robot_ip}:{args.left_robot_port})")
    except Exception as e:
        print(f"❌ 左机械臂连接失败: {e}")
        return
    try:
        right_robot = RM75(ip=args.right_robot_ip, port=args.right_robot_port)
        print(f"✅ 右机械臂连接成功 ({args.right_robot_ip}:{args.right_robot_port})")
    except Exception as e:
        print(f"❌ 右机械臂连接失败: {e}")
        return

    # 3. 初始化相机（自动适配型号）
    print("\n📷 正在初始化相机...")
    front_stream = None if args.disable_front_cam else setup_camera(args.front_serial)
    left_wrist_stream = None if args.disable_left_wrist_cam else setup_camera(args.left_wrist_serial)
    right_wrist_stream = None if args.disable_right_wrist_cam else setup_camera(args.right_wrist_serial)

    # 打印采集说明
    print("\n=== 采集说明 ===")
    print("按回车开始新的一条数据采集（自动创建独立文件夹）")
    print("采集中按空格键停止当前轮采集")
    print("输入 'q' 回车结束程序")
    print("=== 夹爪控制说明 ===")
    print("请在独立脚本 gripper_control.py 中控制夹爪开合")
    print("=" * 70)

    # ==================== 数据采集主循环（文件夹打包）====================
    root_save_dir = Path(args.root_save_dir)
    root_save_dir.mkdir(parents=True, exist_ok=True)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")  # 会话ID（同一批次采集）
    episode_index = 0

    try:
        while True:
            # 等待用户指令
            try:
                command = input(
                    f"\n📝 按回车开始第 {episode_index + 1} 条数据采集，输入 'q' 回车退出: "
                ).strip().lower()
            except EOFError:
                print("检测到 EOF，结束采集。")
                break
            
            if command == "q":
                print("收到退出指令，结束程序。")
                break
            elif command != "":
                print(f"⚠ 未知指令: {command}，请重新输入")
                continue

            # 1. 创建当前episode的独立文件夹（按时间戳命名）
            episode_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            episode_dir = root_save_dir / f"episode_{session_id}_ep{episode_index + 1:03d}_{episode_timestamp}"
            episode_dir.mkdir(exist_ok=True, parents=True)
            print(f"\n📂 当前数据保存至: {episode_dir}")

            # 2. 构建数据字典
            episode = build_episode_dict(args, session_id, episode_index + 1, episode_dir)

            # 3. 开始单轮采集
            episode_index += 1
            steps = collect_dual_episode(
                args,
                episode,
                episode_dir,
                left_robot,
                right_robot,
                left_gripper,
                right_gripper,
                front_stream,
                left_wrist_stream,
                right_wrist_stream,
                dt,
            )

            # 4. 跳过空数据
            if steps == 0:
                print("⚠ 未记录任何样本，本轮数据被跳过。")
                episode_index -= 1
                # 删除空文件夹
                if not any(episode_dir.iterdir()):
                    episode_dir.rmdir()
                continue

            # 5. 确认采集是否成功
            episode["success"] = maybe_prompt_success(episode["success"])

            # 6. 保存pkl文件（与图像文件夹同级）
            pkl_path = episode_dir / f"episode_data.pkl"
            with open(pkl_path, "wb") as fh:
                pickle.dump(episode, fh)

            # ===== 新增：导出 BC 兼容 Trajectory pkl（给 process_pickles.py 用）=====
            if args.export_bc_pkl:
                if episode["success"] is None:
                    raise RuntimeError("export_bc_pkl 需要 success 标记不是 None（请在提示时输入 y/n）")

                demo_outcome = "success" if bool(episode["success"]) else "failure"

                raw_root = (
                    Path(args.data_dir_raw)
                    if args.data_dir_raw is not None
                    else Path(os.environ["DATA_DIR_RAW"])
                )
                out_dir = (
                    raw_root
                    / "raw"
                    / args.controller
                    / args.domain
                    / args.task
                    / args.demo_source
                    / args.randomness
                    / demo_outcome
                )
                out_dir.mkdir(parents=True, exist_ok=True)

                # 组装 Trajectory（process_pickles.py 需要：observations/actions/success + task/furniture）
                traj_obs = []
                traj_actions = []

                for o, a in zip(episode["observations"], episode["actions"]):
                    # 选两路相机：color_image1=left_wrist_rgb（相当于 wrist），color_image2=front_rgb（相当于 front）
                    lw = o["left_wrist_rgb"]
                    fr = o["front_rgb"]
                    if lw is None or fr is None:
                        raise RuntimeError("需要启用 front + left_wrist 相机，否则无法导出 BC pkl")

                    # OpenCV 读到的是 BGR，这里转成 RGB（更符合视觉模型常见约定）
                    color_image1 = cv2.cvtColor(lw, cv2.COLOR_BGR2RGB)
                    color_image2 = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)

                    # robot_state：先按原 14D 约定（tcp + tcp_velocity + gripper_width），再追加 joints（需要配合 geometry.py 的 extra-dims patch）
                    left_tcp = np.asarray(o["left"]["tcp_pose"], dtype=np.float32)          # (7,) pos+quat(xyzw)
                    left_tcp_vel = np.asarray(o["left"]["tcp_velocity"], dtype=np.float32) # (6,) linear+angular
                    left_joints = np.asarray(o["left"]["joint_positions"], dtype=np.float32)

                    # gripper width：直接用采集到的 width（越大越开），没有就退化成 0
                    left_width = float(o["left"].get("gripper_state", {}).get("width", 0.0))

                    base14 = np.concatenate(
                        [
                            left_tcp[:3],           # ee_pos
                            left_tcp[3:7],          # ee_quat (x,y,z,w)
                            left_tcp_vel[:3],       # ee_pos_vel
                            left_tcp_vel[3:6],      # ee_ori_vel
                            np.array([left_width], dtype=np.float32),  # gripper_width
                        ],
                        axis=0,
                    ).astype(np.float32)

                    robot_state = np.concatenate([base14, left_joints], axis=0).astype(np.float32)

                    # action：8D (delta_pos[3], delta_quat[4], gripper[1])，只用 left
                    dp = np.asarray(a["left"]["delta_position"], dtype=np.float32)
                    dq = np.asarray(a["left"]["delta_quaternion"], dtype=np.float32)
                    g = 1.0 if a["left"]["gripper"] == "open" else -1.0
                    action8 = np.concatenate([dp, dq, np.array([g], dtype=np.float32)], axis=0).astype(np.float32)

                    traj_obs.append(
                        {
                            "color_image1": color_image1.astype(np.uint8),
                            "color_image2": color_image2.astype(np.uint8),
                            "robot_state": robot_state,
                            "parts_poses": np.zeros((0,), dtype=np.float32),  # 单臂快速跑通：空
                        }
                    )
                    traj_actions.append(action8)

                traj = {
                    "observations": traj_obs,
                    "actions": np.stack(traj_actions, axis=0).tolist(),
                    "rewards": [0.0] * len(traj_actions),
                    "skills": [0] * len(traj_actions),
                    "success": bool(episode["success"]),
                    "task": args.task,
                    "furniture": args.task,  # 兼容：process_pickles.py 会 data.get("task", data.get("furniture"))
                    "error": False,
                    "error_description": "",
                }

                out_pkl = out_dir / f"{datetime.now().strftime('%Y-%m-%dT%H:%M:%S.%f')}.pkl"
                with open(out_pkl, "wb") as fh:
                    pickle.dump(traj, fh)

                print(f"✅ 已导出 BC raw pkl: {out_pkl}")

            # 7. 采集总结
            print("\n" + "-"*50)
            print(f"✅ 第 {episode_index} 条数据采集完成！")
            print(f"📊 统计信息:")
            print(f"   - 总步数: {steps} 步（{steps*dt:.1f} 秒）")
            print(f"   - 外部相机（D435i）图像: {len(list((episode_dir / 'front_rgb').glob('*.jpg')))} 帧")
            print(f"   - 左手腕相机（D455）图像: {len(list((episode_dir / 'left_wrist_rgb').glob('*.jpg')))} 帧")
            print(f"   - 右手腕相机（D455）图像: {len(list((episode_dir / 'right_wrist_rgb').glob('*.jpg')))} 帧")
            print(f"   - 数据文件: {pkl_path}")
            print(f"   - 成功标记: {episode['success']}")
            print("-"*50 + "\n")

    except KeyboardInterrupt:
        print("\n\n🛑 收到中断信号，正在关闭程序...")
    finally:
        # 清理资源
        print("\n🔧 正在清理资源...")
        if front_stream is not None:
            front_stream.stop()
        if left_wrist_stream is not None:
            left_wrist_stream.stop()
        if right_wrist_stream is not None:
            right_wrist_stream.stop()
        for robot in (left_robot, right_robot):
            if robot is not None:
                try:
                    robot.__exit__(None, None, None)
                except Exception:
                    pass
        # 断开夹爪连接
        left_gripper.disconnect()
        right_gripper.disconnect()
        print("✅ 程序已安全退出")


if __name__ == "__main__":
    # 解决Windows系统兼容性问题
    if os.name == "nt":
        import msvcrt
    else:
        import select
        import termios
        import tty
    main()