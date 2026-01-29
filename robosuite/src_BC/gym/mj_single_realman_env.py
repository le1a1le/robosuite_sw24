import gymnasium as gym
import numpy as np
import mujoco
from mujoco import viewer
import os
from collections import OrderedDict
import torch

from src_BC.common.geometry import np_quat_xyzw_to_wxyz, np_quat_wxyz_to_xyzw
import robosuite.utils.transform_utils as T

# OSC Controller Parameters (Default)
KP = 150
DAMPING_RATIO = 1
KP_NULL = 10
CTRL_FREQ = 20

class OSCControllerNative:
    """
    Native Mujoco implementation of Operational Space Controller (Quat based).
    Adapts logic from osc7dim_BC.py and robosuite.controllers.parts.arm.osc
    """
    def __init__(self, model, data, joint_names, eef_site_name, kp=150, damping_ratio=1, input_max=1, input_min=-1, output_max=None, output_min=None):
        self.model = model
        self.data = data
        self.eef_site_name = eef_site_name
        self.eef_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, eef_site_name)
        
        # Get joint indices
        self.joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        self.dof_ids = []
        for jid in self.joint_ids:
            addr = model.jnt_dofadr[jid]
            self.dof_ids.append(addr)
        self.dof_ids = np.array(self.dof_ids)
        self.actuator_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name.replace("joint", "torq_j")) for name in joint_names] # Assuming naming convention in XML

        self.control_dim = 7 # 3 pos + 4 quat
        
        # Gains
        self.kp = np.array([kp] * 6)
        self.kd = 2 * np.sqrt(self.kp) * damping_ratio
        self.kp_null = KP_NULL
        
        # Limits
        self.input_max = input_max
        self.input_min = input_min
        
        # State
        self.goal_pos = None
        self.goal_ori = None # Rotation matrix
        self.goal_quat = None 
        
    def set_goal(self, action):
        """
        action: 7D [dx, dy, dz, dqx, dqy, dqz, dqw]
        """
        # Scale action if needed (assuming action is already delta)
        delta_pos = action[:3]
        delta_quat = action[3:7] # xyzw
        
        # Update goal
        if self.goal_pos is None:
            self.reset_goal()
            
        # Update position
        self.goal_pos = self.goal_pos + delta_pos
        
        # Update orientation
        # Convert delta quat (xyzw) to matrix
        # Note: T.quat2mat expects wxyz in Robosuite utils if not specified, 
        # but T.quat2mat usually takes [w, x, y, z] or [x, y, z, w]?
        # robosuite.utils.transform_utils.quat2mat docstring says: [x, y, z, w]
        # Let's verify transform_utils.
        
        # Assuming delta_quat is xyzw.
        if np.linalg.norm(delta_quat) > 1e-9:
             delta_rot = T.quat2mat(delta_quat)
             self.goal_ori = np.dot(delta_rot, self.goal_ori)
        
    def reset_goal(self):
        self.goal_pos = self.data.site_xpos[self.eef_site_id].copy()
        self.goal_ori = self.data.site_xmat[self.eef_site_id].reshape(3, 3).copy()

    def run(self):
        # 1. Jacobian
        jac = np.zeros((6, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac[:3], jac[3:], self.eef_site_id)
        
        # Select only arm DoFs
        J = jac[:, self.dof_ids]
        
        # 2. Mass Matrix
        M_full = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, M_full, self.data.qM)
        M = M_full[np.ix_(self.dof_ids, self.dof_ids)]
        
        # 3. Compute Pose Error
        curr_pos = self.data.site_xpos[self.eef_site_id]
        curr_ori = self.data.site_xmat[self.eef_site_id].reshape(3, 3)
        
        pos_err = self.goal_pos - curr_pos
        
        # Orientation error
        # T.mat2quat returns [x, y, z, w]
        # orientation_error in Robosuite
        ori_err = T.orientation_error(self.goal_ori, curr_ori)
        
        # 4. Compute Velocity Error
        # Get site velocity
        # mj_objectVelocity gets velocity in local frame? No, let's use jacobian * qvel
        qvel = self.data.qvel[self.dof_ids]
        xvel = J @ qvel
        vel_pos_err = -xvel[:3]
        vel_ori_err = -xvel[3:]
        
        # 5. Desired Force/Torque in Cartesian Space
        F_des = np.zeros(6)
        F_des[:3] = self.kp[:3] * pos_err + self.kd[:3] * vel_pos_err
        F_des[3:] = self.kp[3:] * ori_err + self.kd[3:] * vel_ori_err
        
        # 6. Operational Space Dynamics
        # Lambda = (J * M^-1 * J^T)^-1
        # Use SVD or lstsq for stability
        Minv = np.linalg.inv(M)
        Lambda_inv = J @ Minv @ J.T
        
        # Damp Lambda_inv for stability
        # Lambda = np.linalg.inv(Lambda_inv + 1e-4 * np.eye(6))
        
        # Easier way: standard OSC formula
        # tau = J^T * Lambda * F_des + nullspace
        
        # To avoid computing Lambda explicitly:
        # Mx_inv = J M^-1 J^T
        # mx_F = Mx_inv \ F_des (solve linear system) -> No, F = Lambda * acc
        # decoupled force = Lambda * F_des
        
        Lambda = np.linalg.pinv(Lambda_inv) # Pseudo-inverse is safer
        F_decoupled = Lambda @ F_des
        
        tau = J.T @ F_decoupled
        
        # 7. Nullspace control (damping / gravity comp)
        # For simplicity, just add gravity compensation and some damping
        # Native Mujoco qfrc_bias contains gravity + coriolis
        tau += self.data.qfrc_bias[self.dof_ids]
        
        # Add nullspace damping to stabilize joints
        # tau_null = -kv_null * qvel
        tau += -self.kp_null * qvel 
        
        return tau

class SingleRealmanEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 20}

    def __init__(self, 
                 task="lamp", # Placeholder
                 render_mode=None, 
                 device="cuda",
                 observation_type="image",
                 headless=True,
                 **kwargs):
        
        super().__init__()
        self.device = device
        self.observation_type = observation_type
        
        # Load Model
        # Assuming the XML is at the known path
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        # robosuite/src_BC/gym/mj_single_realman_env.py -> robosuite/models/assets/robots/RM75_6f/realman_dual_rm75.xml
        # ../../../models/assets/...
        model_path = os.path.join(curr_dir, "../../../models/assets/robots/RM75_6f/realman_dual_rm75.xml")
        
        if not os.path.exists(model_path):
             raise FileNotFoundError(f"Realman XML not found at {model_path}")
             
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        # Setup Controller for Left Arm (as per user implication of left_wrist)
        # XML defines left_joint1 to left_joint7
        self.joint_names = [f"left_joint{i}" for i in range(1, 8)]
        # Need to find the end-effector site. XML defines 'left_center' site in 'left_hand'
        self.eef_site_name = "left_center"
        
        self.controller = OSCControllerNative(self.model, self.data, self.joint_names, self.eef_site_name)
        
        # Renderer
        self.renderer = mujoco.Renderer(self.model, height=240, width=424) # Match teleop params
        
        # Spaces
        # Action: 7 (delta pose) + 1 (gripper) = 8
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(8,), dtype=np.float32)
        
        # Observation
        # Matches teleop_realman6_single.py
        obs_dict = {
            "robot_state": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32), 
            # 16 = 3 pos + 4 quat + 3 lin_vel + 3 ang_vel + 1 gripper + ? 
            # teleop: 3+4+3+3+1 = 14. 
            # But mj_dual_franka_env checks if dim == 14 then makes it 16? 
            # Let's match the teleop exactly: 14 dims + 2 paddings if needed or just 14.
            # Teleop output: ee_pos(3), ee_quat(4), ee_pos_vel(3), ee_ori_vel(3), gripper_width(1). Total 14.
            # robosuite wrapper might expect specific dims. Let's stick to 14 for now.
            "parts_poses": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(0,), dtype=np.float32),
        }
        
        if self.observation_type == "image":
             obs_dict["color_image1"] = gym.spaces.Box(low=0, high=255, shape=(240, 424, 3), dtype=np.uint8)
             obs_dict["color_image2"] = gym.spaces.Box(low=0, high=255, shape=(240, 424, 3), dtype=np.uint8)
             
        self.observation_space = gym.spaces.Dict(obs_dict)
        
        # Initialize
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset_goal()
        
        self.viewer = None
        if render_mode == "human" or not headless:
             self.viewer = viewer.launch_passive(self.model, self.data)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        
        # Set initial config (optional, e.g. home position)
        # Left arm home: qpos indices
        # We can just let it drop or set to 0. XML usually has default 0.
        
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset_goal()
        
        return self._get_obs(), {}

    def step(self, action):
        # Action: 8 dims [dx, dy, dz, dqx, dqy, dqz, dqw, gripper]
        # OSC Control
        
        # 1. Update Controller Goal
        self.controller.set_goal(action[:7])
        
        # 2. Step Simulation (Control Loop)
        # Run controller at lower freq than sim
        sim_steps = int(1 / 0.002 / CTRL_FREQ) # 500Hz Sim / 20Hz Ctrl = 25 steps
        
        for _ in range(sim_steps):
            tau = self.controller.run()
            
            # Apply Torque
            # Map calculated tau to actuator indices
            # self.controller.actuator_ids should align with tau
            self.data.ctrl[self.controller.actuator_ids] = tau
            
            mujoco.mj_step(self.model, self.data)
            
        if self.viewer:
            self.viewer.sync()
            
        obs = self._get_obs()
        reward = 0 # Placeholder
        done = False
        truncated = False
        info = {}
        
        return obs, reward, done, truncated, info

    def _get_obs(self):
        # Robot State
        # ee_pos (3), ee_quat (4), ee_pos_vel (3), ee_ori_vel (3), gripper_width (1)
        
        ee_id = self.controller.eef_site_id
        ee_pos = self.data.site_xpos[ee_id]
        ee_mat = self.data.site_xmat[ee_id].reshape(3, 3)
        ee_quat = T.mat2quat(ee_mat) # [x, y, z, w]
        
        # Velocity
        jac = np.zeros((6, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac[:3], jac[3:], ee_id)
        vel = jac @ self.data.qvel
        lin_vel = vel[:3]
        ang_vel = vel[3:]
        
        gripper_width = 0.0 # TODO: read gripper joint if available
        
        robot_state = np.concatenate([
            ee_pos, ee_quat, lin_vel, ang_vel, [gripper_width]
        ]).astype(np.float32)
        
        obs = {
            "robot_state": robot_state,
            "parts_poses": np.zeros(0, dtype=np.float32)
        }
        
        if self.observation_type == "image":
            # Render cameras
            # "color_image1" (Left Wrist) -> Need to add camera to XML or find it
            # "color_image2" (Front)
            
            # Since XML might not have cameras, we return black images or try to render 'main'
            # XML doesn't seem to have <camera> tags inside <worldbody> except implicit default?
            # Let's check XML again. XML content shows no <camera> tags.
            # We can use viewer camera for front.
            
            self.renderer.update_scene(self.data)
            img = self.renderer.render()
            obs["color_image2"] = img
            obs["color_image1"] = np.zeros_like(img) # Placeholder
            
        return obs

