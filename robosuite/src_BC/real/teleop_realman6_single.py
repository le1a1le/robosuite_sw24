#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import math
import os
import pickle
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import cv2
import pyrealsense2 as rs

from serials import FRONT_CAMERA_SERIAL, LEFT_WRIST_CAMERA_SERIAL
from realman_sdk import RM75
from gripper import GripperController

# ========== 采集基础参数 ==========
COLLECTION_FREQUENCY = 5.0
JPEG_QUALITY = 90
MEDIA_SAVE_INTERVAL = 1.0

SUCCESS_TRUE_VALUES = {"y", "yes", "true", "1"}
SUCCESS_FALSE_VALUES = {"n", "no", "false", "0"}

# 相机参数（沿用你原来的设置）
D455_RGB_WIDTH = 424
D455_RGB_HEIGHT = 240
D455_COLOR_STREAM_FPS = 5
D455_DEPTH_WIDTH = 256
D455_DEPTH_HEIGHT = 144
D455_DEPTH_STREAM_FPS = 90

D435I_RGB_WIDTH = 424
D435I_RGB_HEIGHT = 240
D435I_COLOR_STREAM_FPS = 6
D435I_DEPTH_WIDTH = 256
D435I_DEPTH_HEIGHT = 144
D435I_DEPTH_STREAM_FPS = 90

D435I_SERIAL = FRONT_CAMERA_SERIAL


def precise_wait(deadline: float, slack_time: float = 0.001) -> None:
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


def _compute_pose_delta(current_pose: np.ndarray, previous_pose: Optional[np.ndarray]) -> np.ndarray:
    """
    返回 7D: [dx,dy,dz,dqx,dqy,dqz,dqw]，其中 dq 是 current * inv(previous)
    """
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


def _compute_joint_velocity(current: np.ndarray, previous: Optional[np.ndarray], dt_seconds: float) -> np.ndarray:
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


class RealsenseStream:
    def __init__(self, serial: str, is_d435i: bool = False):
        self.serial = serial
        self.is_d435i = is_d435i
        self.pipeline = rs.pipeline()
        self.config = rs.config()

        if self.is_d435i:
            rgb_w, rgb_h, rgb_fps = D435I_RGB_WIDTH, D435I_RGB_HEIGHT, D435I_COLOR_STREAM_FPS
            dep_w, dep_h, dep_fps = D435I_DEPTH_WIDTH, D435I_DEPTH_HEIGHT, D435I_DEPTH_STREAM_FPS
        else:
            rgb_w, rgb_h, rgb_fps = D455_RGB_WIDTH, D455_RGB_HEIGHT, D455_COLOR_STREAM_FPS
            dep_w, dep_h, dep_fps = D455_DEPTH_WIDTH, D455_DEPTH_HEIGHT, D455_DEPTH_STREAM_FPS

        self.config.enable_device(serial)
        self.config.enable_stream(rs.stream.color, rgb_w, rgb_h, rs.format.bgr8, rgb_fps)
        self.config.enable_stream(rs.stream.depth, dep_w, dep_h, rs.format.z16, dep_fps)

        profile = self.pipeline.start(self.config)
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        time.sleep(1.0)

    def capture(self) -> Tuple[np.ndarray, np.ndarray]:
        frames = self.pipeline.wait_for_frames(timeout_ms=200)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError(f"相机[{self.serial}] 采集帧失败（RGB或深度帧为空）")
        color_img = np.asanyarray(color_frame.get_data()).copy()
        depth_raw = np.asanyarray(depth_frame.get_data()).copy()
        depth_meters = depth_raw.astype(np.float32) * self.depth_scale
        depth_meters[depth_raw == 0] = 0.0
        return color_img, depth_meters

    def stop(self) -> None:
        self.pipeline.stop()


def setup_camera(serial: str) -> Optional[RealsenseStream]:
    if not serial:
        return None
    is_d435i = (serial == D435I_SERIAL)
    try:
        return RealsenseStream(serial=serial, is_d435i=is_d435i)
    except Exception as e:
        print(f"❌ 相机[{serial}] 初始化失败: {e}")
        return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Realman 单臂 teleop 采集（输出贴合 save_raw_rollout 格式）")
    p.add_argument("--task", type=str, required=True, help="任务名（写入 pkl 的 task 字段 + raw 路径组织）")
    p.add_argument("--controller", type=str, default="diffik", choices=["osc", "diffik"])
    p.add_argument("--domain", type=str, default="real", choices=["sim", "real", "distillation"])
    p.add_argument("--demo_source", type=str, default="teleop", choices=["scripted", "rollout", "teleop", "augmentation"])
    p.add_argument("--randomness", type=str, default="low", choices=["low", "low_perturb", "med", "med_perturb", "high", "high_perturb"])
    p.add_argument("--success", type=str2bool, default=None)

    p.add_argument("--data_dir_raw", type=str, default=None, help="覆盖环境变量 DATA_DIR_RAW；不传则用 os.environ['DATA_DIR_RAW']")
    p.add_argument("--root_save_dir", type=str, default="./demo_data_single", help="本地可选：保存一份原始 episode_data.pkl 方便调试")
    p.add_argument("--export_episode_debug", action="store_true", help="同时保存原始 episode_data.pkl（你现在的结构）")

    # 机器人/夹爪
    p.add_argument("--robot_ip", type=str, default="192.168.1.18")
    p.add_argument("--robot_port", type=int, default=8080)
    p.add_argument("--gripper_port", type=str, default="/dev/ttyUSB2")
    p.add_argument("--gripper_open_threshold", type=float, default=0.5)

    # 相机：只用 front + left_wrist（对应 color_image2 + color_image1）
    p.add_argument("--front_serial", type=str, default=FRONT_CAMERA_SERIAL)
    p.add_argument("--left_wrist_serial", type=str, default=LEFT_WRIST_CAMERA_SERIAL)
    p.add_argument("--disable_front_cam", action="store_true")
    p.add_argument("--disable_left_wrist_cam", action="store_true")

    # 采集控制
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--log_every", type=int, default=5)

    return p.parse_args()


def check_auto_stop(args: argparse.Namespace, steps: int, start_time: float) -> Optional[str]:
    if args.max_steps is not None and steps >= args.max_steps:
        return "达到 max_steps 限制，自动停止采集。"
    if args.duration is not None and (time.monotonic() - start_time) >= args.duration:
        return "达到 duration 限制，自动停止采集。"
    return None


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


def _make_robot_state_dict(
    tcp_pose_7: np.ndarray,
    tcp_vel_6: np.ndarray,
    gripper_width: float,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
) -> Dict[str, Any]:
    """
    这部分就是“贴合 io.py/save_raw_rollout 输出”最关键的：robot_state 必须是 dict，
    并包含 src_BC/common/robot_state.py 里 ROBOT_STATES 所需的键：
      ee_pos, ee_quat(xyzw), ee_pos_vel, ee_ori_vel, gripper_width
    """
    tcp_pose_7 = np.asarray(tcp_pose_7, dtype=np.float32).reshape(7)
    tcp_vel_6 = np.asarray(tcp_vel_6, dtype=np.float32).reshape(6)
    joint_pos = np.asarray(joint_pos, dtype=np.float32).reshape(-1)
    joint_vel = np.asarray(joint_vel, dtype=np.float32).reshape(-1)

    return {
        "ee_pos": tcp_pose_7[:3],
        "ee_quat": tcp_pose_7[3:7],          # (x,y,z,w)
        "ee_pos_vel": tcp_vel_6[:3],
        "ee_ori_vel": tcp_vel_6[3:6],
        "gripper_width": float(gripper_width),

        # 下面这些对现有 filter_and_concat_robot_state 不会生效（会被忽略），但对你后续扩展有用
        "joint_positions": joint_pos,
        "joint_velocities": joint_vel,
    }


def _save_bc_raw_pkl(
    args: argparse.Namespace,
    trajectory: Dict[str, Any],
    success: bool,
) -> Path:
    demo_outcome = "success" if success else "failure"
    raw_root = Path(args.data_dir_raw) if args.data_dir_raw else Path(os.environ["DATA_DIR_RAW"])
    out_dir = raw_root / "raw" / args.controller / args.domain / args.task / args.demo_source / args.randomness / demo_outcome
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pkl = out_dir / f"{datetime.now().strftime('%Y-%m-%dT%H:%M:%S.%f')}.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(trajectory, f)
    return out_pkl


def main() -> None:
    args = parse_args()
    dt = 1.0 / COLLECTION_FREQUENCY

    print("🔌 连接夹爪...")
    gripper = GripperController(args.gripper_port)
    gripper.connect()

    print("🤖 连接机械臂...")
    robot = RM75(ip=args.robot_ip, port=args.robot_port)

    print("📷 初始化相机...")
    front_stream = None if args.disable_front_cam else setup_camera(args.front_serial)
    wrist_stream = None if args.disable_left_wrist_cam else setup_camera(args.left_wrist_serial)

    local_root = Path(args.root_save_dir)
    local_root.mkdir(parents=True, exist_ok=True)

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

            # ===== 贴合 save_raw_rollout 格式：我们构造 Trajectory（obs = actions + 1）=====
            observations: List[Dict[str, Any]] = []
            actions: List[np.ndarray] = []
            rewards: List[float] = []

            prev_tcp = None
            prev_joint = None
            prev_time = None

            # prev_obs 暂存（保证 obs 比 actions 多 1）
            prev_obs_dict = None

            print("📥 采集中...按空格停止本条采集。")
            while True:
                sample_time = time.time()

                joints = np.asarray(robot.get_joint_positions(), dtype=float)
                tcp = np.asarray(robot.get_ee_pose(), dtype=float)   # (7,) pos+quat(xyzw)

                dt_vel = None if prev_time is None else sample_time - prev_time
                if dt_vel is not None and dt_vel > 0:
                    joint_vel = _compute_joint_velocity(joints, prev_joint, dt_vel)
                else:
                    joint_vel = np.zeros_like(joints)

                delta_pose_7 = _compute_pose_delta(tcp, prev_tcp)
                if dt_vel is not None and dt_vel > 0:
                    tcp_vel_6 = _compute_tcp_velocity(delta_pose_7, dt_vel)
                else:
                    tcp_vel_6 = np.zeros(6, dtype=float)

                prev_time = sample_time

                # gripper width: 0-1（按你 teleop_realman6.py 的做法）
                gripper_width = float(gripper.get_position() / 100.0)

                # 相机（BGR）
                front_rgb = None
                wrist_rgb = None
                if front_stream is not None:
                    front_rgb, _ = front_stream.capture()
                if wrist_stream is not None:
                    wrist_rgb, _ = wrist_stream.capture()

                if front_rgb is None or wrist_rgb is None:
                    raise RuntimeError("单臂脚本要求 front + left_wrist 两路相机都启用")

                # 变 RGB（process_pickles 期望 uint8 图片；颜色通道按 RGB 更合理）
                color_image1 = cv2.cvtColor(wrist_rgb, cv2.COLOR_BGR2RGB)
                color_image2 = cv2.cvtColor(front_rgb, cv2.COLOR_BGR2RGB)

                robot_state = _make_robot_state_dict(
                    tcp_pose_7=tcp,
                    tcp_vel_6=tcp_vel_6,
                    gripper_width=gripper_width,
                    joint_pos=joints,
                    joint_vel=joint_vel,
                )

                curr_obs = {
                    "robot_state": robot_state,
                    "color_image1": color_image1.astype(np.uint8),
                    "color_image2": color_image2.astype(np.uint8),
                    "parts_poses": np.zeros((0,), dtype=np.float32),
                }

                # 从第 2 帧开始，才能形成一条 action（prev -> curr）
                if prev_tcp is not None and prev_obs_dict is not None:
                    # action 8D: [dx,dy,dz,dqx,dqy,dqz,dqw,gripper]
                    gripper_act = 1.0 if gripper_width >= args.gripper_open_threshold else -1.0
                    action8 = np.concatenate(
                        [
                            delta_pose_7[:3].astype(np.float32),
                            delta_pose_7[3:7].astype(np.float32),
                            np.array([gripper_act], dtype=np.float32),
                        ],
                        axis=0,
                    )
                    observations.append(prev_obs_dict)
                    actions.append(action8)
                    rewards.append(0.0)

                prev_tcp = tcp
                prev_joint = joints
                prev_obs_dict = curr_obs
                steps += 1

                if steps % max(1, args.log_every) == 0:
                    print(f"[{steps:05d}] tcp={np.round(tcp[:3],3)} Δp={np.round(delta_pose_7[:3],4)} grip={gripper_width:.2f}")

                stop_reason = check_auto_stop(args, steps, t_start)
                if stop_reason:
                    print(stop_reason)
                    break
                if spacebar_pressed():
                    print("检测到空格，停止采集。")
                    break

                deadline = t_start + steps * dt
                precise_wait(deadline)

            if prev_obs_dict is None or len(actions) == 0:
                print("⚠ 本条数据不足（action=0），跳过。")
                continue

            # 最后一帧 observation（保证 obs = actions + 1）
            observations.append(prev_obs_dict)

            # success
            success = maybe_prompt_success(args.success)
            if success is None:
                print("⚠ success=None，本条跳过（为了符合 process_pickles 的 success 语义）")
                continue

            traj = {
                "observations": observations,
                "actions": np.stack(actions, axis=0).tolist(),
                "rewards": rewards,
                "skills": [0] * len(actions),
                "success": bool(success),
                "task": args.task,
                "action_type": "delta",   # 对齐 io.py 里 key（不影响 process_pickles）
                "error": False,
                "error_description": "",
            }

            out_pkl = _save_bc_raw_pkl(args, traj, bool(success))
            print(f"✅ 写入 BC raw pkl（贴合 io.py 格式）: {out_pkl}")

            if args.export_episode_debug:
                debug_dir = local_root / f"episode_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                debug_dir.mkdir(parents=True, exist_ok=True)
                with open(debug_dir / "episode_data.pkl", "wb") as f:
                    pickle.dump({"observations": observations, "actions": actions}, f)

    finally:
        try:
            if front_stream is not None:
                front_stream.stop()
            if wrist_stream is not None:
                wrist_stream.stop()
        except Exception:
            pass
        try:
            gripper.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()