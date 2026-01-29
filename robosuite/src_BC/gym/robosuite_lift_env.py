from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import os
import numpy as np
import torch
import gymnasium as gym
import robosuite as suite
import robosuite.utils.transform_utils as T
from robosuite.controllers import load_composite_controller_config
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
import gymnasium.spaces as spaces
from src_BC.common import geometry as C
from src_BC.data_processing.utils import (
    filter_and_concat_robot_state as _filter_and_concat_robot_state,
)


@dataclass
class RobosuiteLiftConfig:
    # env / sim
    headless: bool = True
    control_freq: int = 20
    max_env_steps: int = 700
    robot: str = "Panda"
    controller: str = "OSC_QUAT"
    input_ref_frame: str = "world"
    seed: Optional[int] = None

    # cameras (match collect_human_demonstrations.py)
    camera_external: str = "agentview"
    camera_wrist: str = "robot0_eye_in_hand"
    camera_height: int = 240
    camera_width: int = 320


class RobosuiteLiftEnv:
    """
    Wrapper to use robosuite Lift with src_BC/eval/rollout.py.

    Observation format (matches src_BC expectations + your demo script):
      - robot_state: dict of torch tensors (B, dim)
      - parts_poses: torch tensor (B, 14)
      - if observation_space == "image":
          color_image1: wrist RGB, torch float32 in [0,255], (B, 240, 320, 3)
          color_image2: external RGB, torch float32 in [0,255], (B, 240, 320, 3)

    Notes:
      - Single env only (num_envs=1)
      - action_type currently supports delta only
    """

    def __init__(
        self,
        device: str,
        observation_space: str = "state",  # "state" | "image"
        action_type: str = "delta",
        ctrl_mode: str = "osc",
        cfg: Optional[RobosuiteLiftConfig] = None,
        verbose: bool = False,
    ):
        assert observation_space in ["state", "image"]
        assert action_type in ["delta", "pos", "relative"]

        if action_type != "delta":
            raise NotImplementedError("RobosuiteLiftEnv currently supports action_type=delta only.")

        self._device = torch.device(device)
        self.verbose = verbose

        self.num_envs = 1
        self.task_name = "lift"
        self.furniture_name = "lift"
        self.n_parts_assemble = 1
        self.action_type = action_type
        self.ctrl_mode = ctrl_mode
        self.observation_space = observation_space

        self.cfg = cfg or RobosuiteLiftConfig()
        self._t = 0

        # Controller config (same idea as your demo script)
        controller_config = load_composite_controller_config(controller="BASIC")
        if "right" in controller_config.get("body_parts", {}):
            controller_config["body_parts"]["right"]["type"] = self.cfg.controller  # OSC_QUAT
            controller_config["body_parts"]["right"]["input_type"] = "delta"
            controller_config["body_parts"]["right"]["input_ref_frame"] = self.cfg.input_ref_frame
            controller_config["body_parts"]["right"].setdefault("control_ori", True)
            controller_config["body_parts"]["right"].setdefault("gripper", {"type": "GRIP"})

        # IMPORTANT:
        # - has_offscreen_renderer=True so env.sim.render works
        # - we DO NOT rely on robosuite's obs images; we render manually to guarantee 240x320 + key names
        self._env = suite.make(
            env_name="Lift",
            robots=[self.cfg.robot],
            controller_configs=controller_config,
            has_renderer=not self.cfg.headless,
            has_offscreen_renderer=True,
            renderer="mujoco",
            use_camera_obs=False,
            camera_names=[self.cfg.camera_external, self.cfg.camera_wrist],
            camera_heights=self.cfg.camera_height,
            camera_widths=self.cfg.camera_width,
            camera_depths=False,
            reward_shaping=False,
            ignore_done=True,
            control_freq=self.cfg.control_freq,
            render_gpu_device_id=0,
        )

        if self.cfg.seed is not None:
            try:
                self._env.seed(self.cfg.seed)
            except Exception:
                pass

    # ---------- helpers ----------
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
                print(f"[RobosuiteLiftEnv] render failed camera={camera_name}: {e}")
            return np.zeros((h, w, 3), dtype=np.uint8)

    def _get_grip_site_name(self, robot, arm: str) -> str:
        return robot.gripper[arm].important_sites["grip_site"]

    def _get_robot_state_dict(self) -> Dict[str, np.ndarray]:
        robot = self._env.robots[0]
        arm = "right"

        ee_pos = np.array(robot.sim.data.site_xpos[robot.eef_site_id[arm]], dtype=np.float32)
        ee_quat = T.mat2quat(robot.sim.data.site_xmat[robot.eef_site_id[arm]].reshape(3, 3)).astype(np.float32)  # xyzw

        site_name = self._get_grip_site_name(robot, arm)
        try:
            ee_pos_vel = np.array(robot.sim.data.get_site_xvelp(site_name), dtype=np.float32)
            ee_ori_vel = np.array(robot.sim.data.get_site_xvelr(site_name), dtype=np.float32)
        except Exception:
            ee_pos_vel = np.zeros((3,), dtype=np.float32)
            ee_ori_vel = np.zeros((3,), dtype=np.float32)

        try:
            gq = np.array([robot.sim.data.qpos[i] for i in robot._ref_gripper_joint_pos_indexes[arm]], dtype=np.float32)
            gripper_width = float(np.sum(gq))
        except Exception:
            gripper_width = 0.0

        return {
            "ee_pos": ee_pos,
            "ee_quat": ee_quat,
            "ee_pos_vel": ee_pos_vel,
            "ee_ori_vel": ee_ori_vel,
            "gripper_width": gripper_width,
        }

    def _get_parts_poses(self) -> np.ndarray:
        # 14D: cube_pose(7) + padding(7) (same as your demo script helper)
        try:
            if hasattr(self._env, "cube_body_id"):
                pos = np.array(self._env.sim.data.body_xpos[self._env.cube_body_id], dtype=np.float32)
                quat = T.convert_quat(
                    np.array(self._env.sim.data.body_xquat[self._env.cube_body_id], dtype=np.float32),
                    to="xyzw",
                ).astype(np.float32)
                cube_pose7 = np.concatenate([pos, quat], axis=0)
                return np.concatenate([cube_pose7, np.zeros((7,), dtype=np.float32)], axis=0)
        except Exception:
            pass
        return np.zeros((14,), dtype=np.float32)

    def _obs(self) -> Dict[str, torch.Tensor]:
        # rollout.py expects dict with torch tensors and batch dim = num_envs
        robot_state = self._get_robot_state_dict()
        parts_poses = self._get_parts_poses()

        obs: Dict[str, torch.Tensor] = {
            "robot_state": {
                k: (
                    self._torch(v).unsqueeze(0)
                    if k != "gripper_width"
                    else self._torch(np.array([v], dtype=np.float32)).unsqueeze(0)
                )
                for k, v in robot_state.items()
            },
            "parts_poses": self._torch(parts_poses).unsqueeze(0),
        }

        if self.observation_space == "image":
            # Match collect_human_demonstrations.py:
            # color_image1 = wrist, color_image2 = external
            wrist = self._render_rgb(self.cfg.camera_wrist)
            ext = self._render_rgb(self.cfg.camera_external)

            obs["color_image1"] = (self._torch(wrist, dtype=torch.float32)).unsqueeze(0)  # (1,240,320,3)
            obs["color_image2"] = (self._torch(ext, dtype=torch.float32)).unsqueeze(0)    # (1,240,320,3)

        return obs

    # ---------- API expected by rollout.py ----------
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
            quat = C.np_rot_6d_to_isaac_quat(rot6d[None, :]).squeeze(0)  # xyzw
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

    def step(self, action: torch.Tensor, sample_perturbations: bool = False):
        assert sample_perturbations is False
        self._t += 1

        if isinstance(action, torch.Tensor):
            action_np = action.detach().cpu().numpy()
        else:
            action_np = np.asarray(action)
        action_np = action_np.reshape(self.num_envs, -1)

        a0 = action_np[0]
        vec7, grip, mode = self._action_to_delta7_or_ctrl_input(a0)

        if mode == "physical_delta7":
            norm_delta7 = vec7.copy()
            norm_delta7[:3] = norm_delta7[:3] / 0.05
            norm_delta7[3:6] = norm_delta7[3:6] / 0.5
            norm_delta7[6] = norm_delta7[6] / 1.0
            norm_delta7 = np.clip(norm_delta7, -1.0, 1.0).astype(np.float32)
        else:
            norm_delta7 = vec7

        robot = self._env.robots[0]
        arm = "right"
        gripper_dof = robot.gripper[arm].dof
        gripper_action = np.array([np.sign(grip)] * gripper_dof, dtype=np.float32)

        action_dict = {arm: norm_delta7, f"{arm}_gripper": gripper_action}
        env_action = robot.create_action_vector(action_dict)

        _obs0, _rew0, _done0, _info0 = self._env.step(env_action)

        success = bool(getattr(self._env, "_check_success", lambda: False)())
        done = success or (self._t >= self.cfg.max_env_steps)
        reward = 1.0 if success else 0.0

        obs = self._obs()
        reward_t = self._torch(np.array([[reward]], dtype=np.float32))
        done_t = torch.tensor([[done]], dtype=torch.bool, device=self._device)
        return obs, reward_t, done_t, {}

class RobosuiteLiftGymEnv(gym.Env):
    metadata = {}

    def __init__(
        self,
        observation_space: str = "state",  # "state" | "image"
        action_type: str = "delta",
        ctrl_mode: str = "osc",
        cfg: Optional[RobosuiteLiftConfig] = None,
        verbose: bool = False,
        seed: Optional[int] = None,
    ):
        super().__init__()
        assert observation_space in ["state", "image"]
        assert action_type in ["delta", "pos", "relative"]
        if action_type != "delta":
            raise NotImplementedError("RobosuiteLiftEnv currently supports action_type=delta only.")

        self.verbose = verbose
        self.cfg = cfg or RobosuiteLiftConfig()
        self.observation_space_type = observation_space
        self.action_type = action_type
        self.ctrl_mode = ctrl_mode
        self._t = 0
        self._success = False

        # build robosuite env (same as existing RobosuiteLiftEnv)
        controller_config = load_composite_controller_config(controller="BASIC")
        if "right" in controller_config.get("body_parts", {}):
            controller_config["body_parts"]["right"]["type"] = self.cfg.controller
            controller_config["body_parts"]["right"]["input_type"] = "delta"
            controller_config["body_parts"]["right"]["input_ref_frame"] = self.cfg.input_ref_frame
            controller_config["body_parts"]["right"].setdefault("control_ori", True)
            controller_config["body_parts"]["right"].setdefault("gripper", {"type": "GRIP"})

        self._env = suite.make(
            env_name="Lift",
            robots=[self.cfg.robot],
            controller_configs=controller_config,
            has_renderer=not self.cfg.headless,
            has_offscreen_renderer=True,
            renderer="mujoco",
            use_camera_obs=False,
            camera_names=[self.cfg.camera_external, self.cfg.camera_wrist],
            camera_heights=self.cfg.camera_height,
            camera_widths=self.cfg.camera_width,
            camera_depths=False,
            reward_shaping=False,
            ignore_done=True,
            control_freq=self.cfg.control_freq,
        )
        self.observation_space = spaces.Dict({}) 
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32)

        if seed is None:
            seed = self.cfg.seed
        if seed is not None:
            try:
                self._env.seed(seed)
            except Exception:
                pass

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
                print(f"[RobosuiteLiftGymEnv] render failed camera={camera_name}: {e}")
            return np.zeros((h, w, 3), dtype=np.uint8)

    def _get_grip_site_name(self, robot, arm: str) -> str:
        return robot.gripper[arm].important_sites["grip_site"]

    def _get_robot_state_dict(self) -> Dict[str, np.ndarray]:
        robot = self._env.robots[0]
        arm = "right"

        ee_pos = np.array(robot.sim.data.site_xpos[robot.eef_site_id[arm]], dtype=np.float32)
        ee_quat = T.mat2quat(robot.sim.data.site_xmat[robot.eef_site_id[arm]].reshape(3, 3)).astype(np.float32)

        site_name = self._get_grip_site_name(robot, arm)
        try:
            ee_pos_vel = np.array(robot.sim.data.get_site_xvelp(site_name), dtype=np.float32)
            ee_ori_vel = np.array(robot.sim.data.get_site_xvelr(site_name), dtype=np.float32)
        except Exception:
            ee_pos_vel = np.zeros((3,), dtype=np.float32)
            ee_ori_vel = np.zeros((3,), dtype=np.float32)

        try:
            gq = np.array([robot.sim.data.qpos[i] for i in robot._ref_gripper_joint_pos_indexes[arm]], dtype=np.float32)
            gripper_width = np.array([float(np.sum(gq))], dtype=np.float32)
        except Exception:
            gripper_width = np.array([0.0], dtype=np.float32)

        return {
            "ee_pos": ee_pos,
            "ee_quat": ee_quat,
            "ee_pos_vel": ee_pos_vel,
            "ee_ori_vel": ee_ori_vel,
            "gripper_width": gripper_width,  # (1,)
        }

    def _get_parts_poses(self) -> np.ndarray:
        try:
            if hasattr(self._env, "cube_body_id"):
                pos = np.array(self._env.sim.data.body_xpos[self._env.cube_body_id], dtype=np.float32)
                quat = T.convert_quat(
                    np.array(self._env.sim.data.body_xquat[self._env.cube_body_id], dtype=np.float32),
                    to="xyzw",
                ).astype(np.float32)
                cube_pose7 = np.concatenate([pos, quat], axis=0)
                return np.concatenate([cube_pose7, np.zeros((7,), dtype=np.float32)], axis=0)
        except Exception:
            pass
        return np.zeros((14,), dtype=np.float32)

    def _obs(self) -> Dict[str, np.ndarray]:
        obs = {
            "robot_state": self._get_robot_state_dict(),
            "parts_poses": self._get_parts_poses(),
        }
        if self.observation_space_type == "image":
            obs["color_image1"] = self._render_rgb(self.cfg.camera_wrist)    # (240,320,3) uint8
            obs["color_image2"] = self._render_rgb(self.cfg.camera_external) # (240,320,3) uint8
        return obs

    def reset(self, *, seed=None, options=None):
        self._t = 0
        self._success = False
        self._env.reset()
        return self._obs(), {}

    # reuse your existing action conversion from RobosuiteLiftEnv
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

    def step(self, action: np.ndarray):
        self._t += 1

        action = np.asarray(action).reshape(-1)
        vec7, grip, mode = self._action_to_delta7_or_ctrl_input(action)

        if mode == "physical_delta7":
            norm_delta7 = vec7.copy()
            norm_delta7[:3] = norm_delta7[:3] / 0.05
            norm_delta7[3:6] = norm_delta7[3:6] / 0.5
            norm_delta7[6] = norm_delta7[6] / 1.0
            norm_delta7 = np.clip(norm_delta7, -1.0, 1.0).astype(np.float32)
        else:
            norm_delta7 = vec7

        robot = self._env.robots[0]
        arm = "right"
        gripper_dof = robot.gripper[arm].dof
        gripper_action = np.array([np.sign(grip)] * gripper_dof, dtype=np.float32)

        action_dict = {arm: norm_delta7, f"{arm}_gripper": gripper_action}
        env_action = robot.create_action_vector(action_dict)
        self._env.step(env_action)

        # latch success but DO NOT terminate early (keeps all envs in sync for rollout.py)
        success_now = bool(getattr(self._env, "_check_success", lambda: False)())
        if success_now:
            self._success = True

        reward = 1.0 if success_now else 0.0
        terminated = False
        truncated = bool(self._t >= self.cfg.max_env_steps)

        info = {"success": self._success}
        return self._obs(), reward, terminated, truncated, info


# --------------- vector wrapper (torch I/O, rollout.py-compatible) ---------------
class RobosuiteLiftVecEnv(gym.Env):
    def __init__(
        self,
        num_envs: int,
        device: str,
        observation_space: str = "state",
        action_type: str = "delta",
        ctrl_mode: str = "osc",
        cfg: Optional[RobosuiteLiftConfig] = None,
        verbose: bool = False,
        base_seed: Optional[int] = None,
        local_rank: Optional[int] = None,  # 新增参数
    ):
        super().__init__()
        assert num_envs >= 1
        self.num_envs = num_envs
        self._device = torch.device(device)

        if local_rank is None:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.local_rank = local_rank

        # NOTE: AsyncVectorEnv uses subprocesses; MuJoCo usually needs spawn-safe setup.
        def make_env(rank: int):
            def _thunk():
                target_gpu = self.local_rank

                if torch.cuda.is_available():
                    os.environ["CUDA_VISIBLE_DEVICES"] = str(target_gpu)
                    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
                    print(f"[RobosuiteLiftVecEnv] Sub-env rank={rank} bound to GPU {target_gpu} (local_rank={self.local_rank})")



                s = None if base_seed is None else int(base_seed) + rank
                return RobosuiteLiftGymEnv(
                    observation_space=observation_space,
                    action_type=action_type,
                    ctrl_mode=ctrl_mode,
                    cfg=cfg,
                    verbose=verbose,
                    seed=s,
                )
            return _thunk

        VectorEnv = SyncVectorEnv if num_envs == 1 else AsyncVectorEnv
        self.envs = VectorEnv([make_env(i) for i in range(num_envs)])

        # dummy env for metadata
        self.task_name = "lift"
        self.furniture_name = "lift"
        self.n_parts_assemble = 1
        self.action_type = action_type
        self.ctrl_mode = ctrl_mode
        self.observation_space = observation_space

    def _torchify(self, data):
        # recursively convert numpy -> torch on target device
        if isinstance(data, dict):
            return {k: self._torchify(v) for k, v in data.items()}
        if isinstance(data, np.ndarray):
            # keep uint8 as uint8, otherwise float32
            if data.dtype == np.uint8:
                return torch.from_numpy(data).to(self._device)
            return torch.from_numpy(data).float().to(self._device)
        # scalars
        if isinstance(data, (float, int, bool, np.floating, np.integer)):
            return torch.as_tensor(data, device=self._device)
        return data

    def reset(self):
        obs, _ = self.envs.reset()
        obs_t = self._torchify(obs)

        # rollout.py expects batch dim = num_envs, so vector env stacking is perfect.
        # But rewards/dones in rollout.py are shaped (num_envs, 1), we keep that convention in step().
        return obs_t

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
        # Ensure tensors on the right device and have batch dim
        for k, v in robot_state.items():
            if not isinstance(v, torch.Tensor):
                v = torch.as_tensor(v, dtype=torch.float32, device=self._device)
            else:
                v = v.to(device=self._device, dtype=torch.float32)
            if v.ndim == 1:
                v = v.unsqueeze(0)
            robot_state[k] = v
        return _filter_and_concat_robot_state(robot_state)