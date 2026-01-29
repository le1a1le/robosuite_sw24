from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import os
import numpy as np
import torch
import gymnasium as gym
import gymnasium.spaces as spaces
import robosuite as suite
import robosuite.utils.transform_utils as T
from robosuite.controllers import load_composite_controller_config
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv

from src_BC.common import geometry as C
from src_BC.data_processing.utils import (
    filter_and_concat_robot_state as _filter_and_concat_robot_state,
)


@dataclass
class RobosuiteBimanualPegHoleConfig:
    # env / sim
    headless: bool = True
    control_freq: int = 20
    max_env_steps: int = 1000
    robot: str = "DualUR5e"
    controller: str = "OSC_QUAT"
    input_ref_frame: str = "world"
    seed: Optional[int] = None
    gripper_types: Optional[list] = None  # e.g. ["PGI40Gripper","PGI40Gripper"]

    # cameras
    camera_external: str = "agentview"
    camera_right_wrist: str = "robot0_right_wrist_view"
    camera_left_wrist: str = "robot0_left_wrist_view"
    camera_height: int = 240
    camera_width: int = 320


class RobosuiteBimanualPegHoleEnv:
    """
    Wrapper for BimanualPegHole to be used by src_BC/eval/rollout.py.

    Observation dict:
      - robot_state: dict of torch tensors (B, dim)
      - parts_poses: torch tensor (B, 14) -> peg_pose7 + hole_pose7
      - if observation_space == "image":
          color_image1: wrist
          color_image2: external
    """

    def __init__(
        self,
        device: str,
        observation_space: str = "state",
        action_type: str = "delta",
        ctrl_mode: str = "osc",
        cfg: Optional[RobosuiteBimanualPegHoleConfig] = None,
        verbose: bool = False,
        render_gpu_device_id: int = 0,
    ):
        assert observation_space in ["state", "image"]
        assert action_type in ["delta", "pos", "relative"]

        if action_type != "delta":
            raise NotImplementedError("BimanualPegHoleEnv currently supports action_type=delta only.")

        self._device = torch.device(device)
        self.verbose = verbose
        self.num_envs = 1
        self.task_name = "bimanual_peg_hole"
        self.furniture_name = "bimanual_peg_hole"
        self.n_parts_assemble = 2
        self.action_type = action_type
        self.ctrl_mode = ctrl_mode
        self.observation_space = observation_space
        self.cfg = cfg or RobosuiteBimanualPegHoleConfig()
        self._t = 0

        # Controller config for right/left arms
        controller_config = load_composite_controller_config(controller="BASIC")
        for arm in ["right", "left"]:
            if arm in controller_config.get("body_parts", {}):
                controller_config["body_parts"][arm]["type"] = self.cfg.controller
                controller_config["body_parts"][arm]["input_type"] = "delta"
                controller_config["body_parts"][arm]["input_ref_frame"] = self.cfg.input_ref_frame
                controller_config["body_parts"][arm].setdefault("control_ori", True)
                controller_config["body_parts"][arm].setdefault("gripper", {"type": "GRIP"})

        self._env = suite.make(
            env_name="BimanualPegHole",
            robots=self.cfg.robot,
            gripper_types=self.cfg.gripper_types,
            controller_configs=controller_config,
            has_renderer=not self.cfg.headless,
            has_offscreen_renderer=True,
            renderer="mujoco",
            use_camera_obs=False,
            camera_names=[self.cfg.camera_external, self.cfg.camera_right_wrist, self.cfg.camera_left_wrist],
            camera_heights=self.cfg.camera_height,
            camera_widths=self.cfg.camera_width,
            camera_depths=False,
            reward_shaping=False,
            ignore_done=True,
            control_freq=self.cfg.control_freq,
            render_gpu_device_id=render_gpu_device_id,
        )

        if self.cfg.seed is not None:
            try:
                self._env.seed(self.cfg.seed)
            except Exception:
                pass

    def _torch(self, x, dtype=torch.float32):
        if isinstance(x, torch.Tensor):
            return x.to(device=self._device, dtype=dtype)
        return torch.as_tensor(x, dtype=dtype, device=self._device)

    def _render_rgb(self, camera_name: str) -> np.ndarray:
        h, w = int(self.cfg.camera_height), int(self.cfg.camera_width)
        try:
            img = self._env.sim.render(camera_name=camera_name, width=w, height=h, depth=False)
            img = np.asarray(img)
            if img.shape != (h, w, 3):
                img = img.reshape(h, w, 3)
            if img.dtype != np.uint8:
                img = img.astype(np.uint8)
            return img
        except Exception as e:
            if self.verbose:
                print(f"[BimanualPegHoleEnv] render failed camera={camera_name}: {e}")
            return np.zeros((h, w, 3), dtype=np.uint8)

    def _get_arm_state(self, robot, arm: str) -> Dict[str, np.ndarray]:
        ee_pos = np.array(robot.sim.data.site_xpos[robot.eef_site_id[arm]], dtype=np.float32)
        ee_quat = T.mat2quat(
            robot.sim.data.site_xmat[robot.eef_site_id[arm]].reshape(3, 3)
        ).astype(np.float32)  # xyzw

        site_name = robot.gripper[arm].important_sites["grip_site"]
        try:
            ee_pos_vel = np.array(robot.sim.data.get_site_xvelp(site_name), dtype=np.float32)
            ee_ori_vel = np.array(robot.sim.data.get_site_xvelr(site_name), dtype=np.float32)
        except Exception:
            ee_pos_vel = np.zeros((3,), dtype=np.float32)
            ee_ori_vel = np.zeros((3,), dtype=np.float32)

        try:
            gq = np.array(
                [robot.sim.data.qpos[i] for i in robot._ref_gripper_joint_pos_indexes[arm]],
                dtype=np.float32,
            )
            gripper_width = float(np.sum(gq))
        except Exception:
            gripper_width = 0.0

        return {
            "ee_pos": ee_pos,
            "ee_quat": ee_quat,
            "ee_pos_vel": ee_pos_vel,
            "ee_ori_vel": ee_ori_vel,
            "gripper_width": np.array([gripper_width], dtype=np.float32),
        }

    def _get_robot_state_dict(self) -> Dict[str, np.ndarray]:
        robot = self._env.robots[0]
        right = self._get_arm_state(robot, "right")
        left = self._get_arm_state(robot, "left")

    
        return {
            "ee_pos": np.concatenate([right["ee_pos"], left["ee_pos"]], axis=0),
            "ee_quat": np.concatenate([right["ee_quat"], left["ee_quat"]], axis=0),
            "ee_pos_vel": np.concatenate([right["ee_pos_vel"], left["ee_pos_vel"]], axis=0),
            "ee_ori_vel": np.concatenate([right["ee_ori_vel"], left["ee_ori_vel"]], axis=0),
            "gripper_width": np.concatenate([right["gripper_width"], left["gripper_width"]], axis=0),
        }

    def _physical8_to_osc_quat_input7(self, a8: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        a8: [dpos_phys(3), dquat_xyzw(4), grip_sign(1)]
        returns:
        - delta7_norm: controller-input space (before scale_action), clipped to [-1,1]
        - grip_sign: float
        """
        a8 = np.asarray(a8, dtype=np.float32)
        dpos = a8[:3]
        dquat = a8[3:7]  # xyzw
        grip = float(a8[7])

        # pos: inverse of OSC pos_scale=0.05
        dpos_norm = dpos / 0.05

        # quat: inverse of common OSC_QUAT scaling assumption (xyz scaled by 0.5)
        quat_in = dquat.copy()
        quat_in[:3] = quat_in[:3] / 0.5

        delta7_norm = np.concatenate([dpos_norm, quat_in], axis=0)
        delta7_norm = np.clip(delta7_norm, -1.0, 1.0).astype(np.float32)

        grip_sign = float(np.sign(grip)) if grip != 0 else -1.0
        return delta7_norm, grip_sign

    def _get_parts_poses(self) -> np.ndarray:
        try:
            if hasattr(self._env, "peg_id") and hasattr(self._env, "hole_id"):
                peg_pos = np.array(self._env.sim.data.body_xpos[self._env.peg_id], dtype=np.float32)
                peg_quat = T.convert_quat(
                    np.array(self._env.sim.data.body_xquat[self._env.peg_id], dtype=np.float32),
                    to="xyzw",
                ).astype(np.float32)
                hole_pos = np.array(self._env.sim.data.body_xpos[self._env.hole_id], dtype=np.float32)
                hole_quat = T.convert_quat(
                    np.array(self._env.sim.data.body_xquat[self._env.hole_id], dtype=np.float32),
                    to="xyzw",
                ).astype(np.float32)
                return np.concatenate([peg_pos, peg_quat, hole_pos, hole_quat], axis=0)
        except Exception:
            pass
        return np.zeros((14,), dtype=np.float32)

    def _obs(self) -> Dict[str, torch.Tensor]:
        robot_state = self._get_robot_state_dict()
        parts_poses = self._get_parts_poses()

        robot_state_dict = {
            k: self._torch(v).unsqueeze(0) for k, v in robot_state.items()
        }

        obs: Dict[str, torch.Tensor] = {
            "robot_state": robot_state_dict,

            "parts_poses": self._torch(parts_poses).unsqueeze(0),
        }

        if self.observation_space == "image":
            img0 = self._render_rgb(self.cfg.camera_right_wrist)  # ✅ color_image0
            img1 = self._render_rgb(self.cfg.camera_left_wrist)   # ✅ color_image1
            img2 = self._render_rgb(self.cfg.camera_external)     # ✅ color_image2
            obs["color_image0"] = self._torch(img0, dtype=torch.float32).unsqueeze(0)
            obs["color_image1"] = self._torch(img1, dtype=torch.float32).unsqueeze(0)
            obs["color_image2"] = self._torch(img2, dtype=torch.float32).unsqueeze(0)

        return obs

    def reset(self):
        self._t = 0
        self._env.reset()
        return self._obs()

    def filter_and_concat_robot_state(self, robot_state: Dict[str, torch.Tensor]) -> torch.Tensor:
        for k, v in robot_state.items():
            if not isinstance(v, torch.Tensor):
                v = torch.as_tensor(v, dtype=torch.float32, device=self._device)
            else:
                v = v.to(device=self._device, dtype=torch.float32)
            if v.ndim == 1:
                v = v.unsqueeze(0)
            robot_state[k] = v
        return _filter_and_concat_robot_state(robot_state)

    def _action_to_delta7_or_ctrl_input(self, action: np.ndarray) -> Tuple[np.ndarray, float, str]:
        if action.shape[-1] == 10:
            dpos = action[:3]
            rot6d = action[3:9]
            quat = C.np_rot_6d_to_isaac_quat(rot6d[None, :]).squeeze(0)
            grip = float(action[9])

            qn = np.linalg.norm(quat)
            if qn < 1e-8:
                quat = np.array([0, 0, 0, 1], dtype=np.float32)
            else:
                quat = (quat / qn).astype(np.float32)

            delta7 = np.concatenate([dpos.astype(np.float32), quat.astype(np.float32)], axis=0)
            return delta7, float(np.clip(grip, -1.0, 1.0)), "physical_delta7"

        elif action.shape[-1] == 8:
            delta7_norm = action[:7].astype(np.float32)
            grip = float(action[7])
            delta7_norm = np.clip(delta7_norm, -1.0, 1.0).astype(np.float32)
            return delta7_norm, float(np.clip(grip, -1.0, 1.0)), "controller_input"

        raise ValueError(f"Unsupported action dim: {action.shape}")

    def _split_action(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        action = np.asarray(action).astype(np.float32)
        if action.shape[-1] != 16:
            raise ValueError(f"Expected 16D action (8D per arm), got {action.shape[-1]}")
        return action[:8], action[8:]

    def step(self, action: torch.Tensor, sample_perturbations: bool = False):
        assert sample_perturbations is False
        self._t += 1

        if isinstance(action, torch.Tensor):
            action_np = action.detach().cpu().numpy()
        else:
            action_np = np.asarray(action)
        action_np = action_np.reshape(self.num_envs, -1)

        a0 = action_np[0]
        a_r, a_l = self._split_action(a0)

        delta7_norm_r, grip_r= self._physical8_to_osc_quat_input7(a_r)
        delta7_norm_l, grip_l = self._physical8_to_osc_quat_input7(a_l)

 

        robot = self._env.robots[0]
        gripper_dof_r = robot.gripper["right"].dof
        gripper_dof_l = robot.gripper["left"].dof
        gripper_action_r = np.array([np.sign(grip_r)] * gripper_dof_r, dtype=np.float32)
        gripper_action_l = np.array([np.sign(grip_l)] * gripper_dof_l, dtype=np.float32)

        action_dict = {
            "right": delta7_norm_r,
            "left": delta7_norm_l,
            "right_gripper": gripper_action_r,
            "left_gripper": gripper_action_l,
        }
        env_action = robot.create_action_vector(action_dict)
        self._env.step(env_action)

        success = bool(getattr(self._env, "_check_success", lambda: False)())
        done = success or (self._t >= self.cfg.max_env_steps)
        reward = 1.0 if success else 0.0

        obs = self._obs()
        reward_t = self._torch(np.array([[reward]], dtype=np.float32))
        done_t = torch.tensor([[done]], dtype=torch.bool, device=self._device)
        return obs, reward_t, done_t, {}


class RobosuiteBimanualPegHoleGymEnv(gym.Env):
    metadata = {}

    def __init__(self, observation_space: str = "state", action_type: str = "delta", ctrl_mode: str = "osc",
                 cfg: Optional[RobosuiteBimanualPegHoleConfig] = None, verbose: bool = False,
                 seed: Optional[int] = None, render_gpu_device_id: int = 0):
        super().__init__()
        self.verbose = verbose
        self.cfg = cfg or RobosuiteBimanualPegHoleConfig()
        self.observation_space_type = observation_space
        self.action_type = action_type
        self.ctrl_mode = ctrl_mode
        self._t = 0
        self._success = False

        controller_config = load_composite_controller_config(controller="BASIC")
        for arm in ["right", "left"]:
            if arm in controller_config.get("body_parts", {}):
                controller_config["body_parts"][arm]["type"] = self.cfg.controller
                controller_config["body_parts"][arm]["input_type"] = "delta"
                controller_config["body_parts"][arm]["input_ref_frame"] = self.cfg.input_ref_frame
                controller_config["body_parts"][arm].setdefault("control_ori", True)
                controller_config["body_parts"][arm].setdefault("gripper", {"type": "GRIP"})

        self._env = suite.make( 
            env_name="BimanualPegHole",
            robots=self.cfg.robot,
            gripper_types=self.cfg.gripper_types,
            controller_configs=controller_config,
            has_renderer=not self.cfg.headless,
            has_offscreen_renderer=True,
            renderer="mujoco",
            use_camera_obs=False,
            # ✅ align to teleop + DualUR5e XML
            camera_names=[self.cfg.camera_external, self.cfg.camera_right_wrist, self.cfg.camera_left_wrist],
            camera_heights=self.cfg.camera_height,
            camera_widths=self.cfg.camera_width,
            camera_depths=False,
            reward_shaping=False,
            ignore_done=True,
            control_freq=self.cfg.control_freq,
            render_gpu_device_id=render_gpu_device_id,
        )

        # ✅ teleop action is 16D physical (8D per arm)
        self.action_space = spaces.Box(low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32)
        # keep as-is (you don't rely on gym space shapes downstream)
        self.observation_space = spaces.Dict({})

        if seed is None:
            seed = self.cfg.seed
        if seed is not None:
            try:
                self._env.seed(seed)
            except Exception:
                pass

    # ... keep _render_rgb and _get_arm_state unchanged ...

    def _get_robot_state_dict(self) -> Dict[str, np.ndarray]:
        robot = self._env.robots[0]
        right = self._get_arm_state(robot, "right")
        left = self._get_arm_state(robot, "left")

        return {
            "ee_pos": np.concatenate([right["ee_pos"], left["ee_pos"]], axis=0),
            "ee_quat": np.concatenate([right["ee_quat"], left["ee_quat"]], axis=0),
            "ee_pos_vel": np.concatenate([right["ee_pos_vel"], left["ee_pos_vel"]], axis=0),
            "ee_ori_vel": np.concatenate([right["ee_ori_vel"], left["ee_ori_vel"]], axis=0),
            "gripper_width": np.concatenate([right["gripper_width"], left["gripper_width"]], axis=0),
        }

    def _get_parts_poses(self) -> np.ndarray:
        # keep your existing 14D peg_pose7 + hole_pose7
        try:
            if hasattr(self._env, "peg_id") and hasattr(self._env, "hole_id"):
                peg_pos = np.array(self._env.sim.data.body_xpos[self._env.peg_id], dtype=np.float32)
                peg_quat = T.convert_quat(
                    np.array(self._env.sim.data.body_xquat[self._env.peg_id], dtype=np.float32),
                    to="xyzw",
                ).astype(np.float32)
                hole_pos = np.array(self._env.sim.data.body_xpos[self._env.hole_id], dtype=np.float32)
                hole_quat = T.convert_quat(
                    np.array(self._env.sim.data.body_xquat[self._env.hole_id], dtype=np.float32),
                    to="xyzw",
                ).astype(np.float32)
                return np.concatenate([peg_pos, peg_quat, hole_pos, hole_quat], axis=0)
        except Exception:
            pass
        return np.zeros((14,), dtype=np.float32)

    def _obs(self) -> Dict[str, np.ndarray]:
        obs = {
            "robot_state": self._get_robot_state_dict(),  # ✅ dict-of-dict
            "parts_poses": self._get_parts_poses(),
        }
        if self.observation_space_type == "image":
            # ✅ align to teleop key names and ordering
            obs["color_image0"] = self._render_rgb(self.cfg.camera_right_wrist)
            obs["color_image1"] = self._render_rgb(self.cfg.camera_left_wrist)
            obs["color_image2"] = self._render_rgb(self.cfg.camera_external)
        return obs

    # ✅ same conversion as RobosuiteTwoArmLiftEnv (teleop physical8 -> osc_quat input7)
    def _physical8_to_osc_quat_input7(self, a8: np.ndarray) -> Tuple[np.ndarray, float]:
        a8 = np.asarray(a8, dtype=np.float32)
        dpos = a8[:3]
        dquat = a8[3:7]  # xyzw
        grip = float(a8[7])

        dpos_norm = dpos / 0.05
        quat_in = dquat.copy()
        quat_in[:3] = quat_in[:3] / 0.5

        delta7_norm = np.concatenate([dpos_norm, quat_in], axis=0)
        delta7_norm = np.clip(delta7_norm, -1.0, 1.0).astype(np.float32)

        grip_sign = float(np.sign(grip)) if grip != 0 else -1.0
        return delta7_norm, grip_sign

    def _split_action(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape[-1] != 16:
            raise ValueError(f"Expected 16D action (8D per arm), got {action.shape[-1]}")
        return action[:8], action[8:]

    def reset(self, *, seed=None, options=None):
        self._t = 0
        self._success = False
        self._env.reset()
        return self._obs(), {}

    def step(self, action):
        self._t += 1

        a_r, a_l = self._split_action(np.asarray(action))
        delta7_norm_r, grip_r = self._physical8_to_osc_quat_input7(a_r)
        delta7_norm_l, grip_l = self._physical8_to_osc_quat_input7(a_l)

        robot = self._env.robots[0]
        gripper_action_r = np.array([np.sign(grip_r)] * robot.gripper["right"].dof, dtype=np.float32)
        gripper_action_l = np.array([np.sign(grip_l)] * robot.gripper["left"].dof, dtype=np.float32)

        action_dict = {
            "right": delta7_norm_r,
            "left": delta7_norm_l,
            "right_gripper": gripper_action_r,
            "left_gripper": gripper_action_l,
        }
        env_action = robot.create_action_vector(action_dict)
        self._env.step(env_action)

        success_now = bool(getattr(self._env, "_check_success", lambda: False)())
        if success_now:
            self._success = True

        reward = 1.0 if success_now else 0.0
        terminated = False
        truncated = bool(self._t >= self.cfg.max_env_steps)
        info = {"success": self._success}
        return self._obs(), reward, terminated, truncated, info

        
class RobosuiteBimanualPegHoleVecEnv(gym.Env):
    def __init__(
        self,
        num_envs: int,
        device: str,
        observation_space: str = "state",
        action_type: str = "delta",
        ctrl_mode: str = "osc",
        cfg: Optional[RobosuiteBimanualPegHoleConfig] = None,
        verbose: bool = False,
        base_seed: Optional[int] = None,
        local_rank: Optional[int] = None,
    ):
        super().__init__()
        assert num_envs >= 1
        self.num_envs = num_envs
        self._device = torch.device(device)

        if local_rank is None:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.local_rank = local_rank

        def make_env(rank: int):
            def _thunk():
                target_gpu = self.local_rank
                if torch.cuda.is_available():
                    os.environ["CUDA_VISIBLE_DEVICES"] = str(target_gpu)
                    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
                    print(f"[BimanualPegHoleVecEnv] Sub-env rank={rank} bound to GPU {target_gpu} (local_rank={self.local_rank})")
                s = None if base_seed is None else int(base_seed) + rank
                return RobosuiteBimanualPegHoleGymEnv(
                    observation_space=observation_space,
                    action_type=action_type,
                    ctrl_mode=ctrl_mode,
                    cfg=cfg,
                    verbose=verbose,
                    seed=s,
                    render_gpu_device_id=0,
                )
            return _thunk

        VectorEnv = SyncVectorEnv if num_envs == 1 else AsyncVectorEnv
        self.envs = VectorEnv([make_env(i) for i in range(num_envs)])

        self.task_name = "bimanual_peg_hole"
        self.furniture_name = "bimanual_peg_hole"
        self.n_parts_assemble = 2
        self.action_type = action_type
        self.ctrl_mode = ctrl_mode
        self.observation_space = observation_space

    def _torchify(self, data):
        if isinstance(data, dict):
            return {k: self._torchify(v) for k, v in data.items()}
        if isinstance(data, np.ndarray):
            if data.dtype == np.uint8:
                return torch.from_numpy(data).to(self._device)
            return torch.from_numpy(data).float().to(self._device)
        if isinstance(data, (float, int, bool, np.floating, np.integer)):
            return torch.as_tensor(data, device=self._device)
        return data

    def reset(self):
        obs, _ = self.envs.reset()
        return self._torchify(obs)

    def step(self, actions: torch.Tensor, sample_perturbations: bool = False):
        assert sample_perturbations is False
        if isinstance(actions, torch.Tensor):
            actions_np = actions.detach().cpu().numpy()
        else:
            actions_np = np.asarray(actions)

        obs, rewards, terms, truncs, infos = self.envs.step(actions_np)
        obs_t = self._torchify(obs)
        rewards_t = torch.from_numpy(np.asarray(rewards, dtype=np.float32)).to(self._device).view(self.num_envs, 1)
        dones = np.logical_or(terms, truncs)
        dones_t = torch.from_numpy(dones).to(self._device).view(self.num_envs, 1)
        return obs_t, rewards_t, dones_t, infos

    def filter_and_concat_robot_state(self, robot_state: Dict[str, torch.Tensor]) -> torch.Tensor:
        for k, v in robot_state.items():
            if not isinstance(v, torch.Tensor):
                v = torch.as_tensor(v, dtype=torch.float32, device=self._device)
            else:
                v = v.to(device=self._device, dtype=torch.float32)
            if v.ndim == 1:
                v = v.unsqueeze(0)
            robot_state[k] = v
        return _filter_and_concat_robot_state(robot_state)