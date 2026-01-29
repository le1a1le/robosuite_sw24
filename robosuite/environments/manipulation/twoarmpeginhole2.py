import numpy as np

import robosuite.utils.transform_utils as T
from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.bases import RealmanBase
from robosuite.models.objects import CylinderObject, PlateWithHoleObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import CustomMaterial, array_to_string, find_elements
from robosuite.utils.observables import Observable, sensor
import robosuite as  suite
from pprint import pprint
from collections import OrderedDict

_flip_last_dim_fn = lambda offset: offset[:-1] + [-1 * offset[-1]]
_OBJECT_POS_OFFSET_FN = {
    "GR1FloatingBody": {
        "peg": _flip_last_dim_fn,
        "hole": _flip_last_dim_fn,
    },
    "GR1": {
        "peg": _flip_last_dim_fn,
        "hole": _flip_last_dim_fn,
    },
    "G1": {
        "peg": _flip_last_dim_fn,
        "hole": _flip_last_dim_fn,
    },
    "G1FloatingBody": {"peg": _flip_last_dim_fn, "hole": _flip_last_dim_fn},
}


class TwoArmPegInHole2(TwoArmEnv):
    """
    与 TwoArmPegInHole 类似，但把 peg 和 hole 放在桌面上（而不是挂在末端）
    并在机械臂末端装上夹爪（如果未传入 gripper_types，则默认使用 "default"）。
    其它参数与原实现保持一致。
    """

    def __init__(
        self,
        robots,
        env_configuration="single-robot",
        controller_configs=None,
        gripper_types=None,
        initialization_noise="default",
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        peg_radius=(0.015, 0.03),
        peg_length=0.13,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        lite_physics=True,
        horizon=1000,
        ignore_done=False,
        hard_reset=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mjviewer",
        renderer_config=None,
    ):
        # 如果没有显式传入 gripper_types，则默认装上 "default" 夹爪
        if gripper_types is None:
            gripper_types = "Robotiq85Gripper"

        # reward configuration
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping

        # whether to use ground-truth object states
        self.use_object_obs = use_object_obs

        # Save peg specs
        self.peg_radius = peg_radius
        self.peg_length = peg_length
     

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            base_types="default",
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            lite_physics=lite_physics,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer=renderer,
            renderer_config=renderer_config,
        
            
        )

    def reward(self, action=None):
        reward = 0
        if self._check_success():
            reward = 1.0

        if self.reward_shaping:
            t, d, cos = self._compute_orientation()
            hole_pos = self.sim.data.body_xpos[self.hole_body_id]
            gripper_site_pos = self.sim.data.body_xpos[self.peg_body_id]
            dist = np.linalg.norm(gripper_site_pos - hole_pos)
            reaching_reward = 1 - np.tanh(1.0 * dist)
            reward += reaching_reward
            reward += 1 - np.tanh(d)
            reward += 1 - np.tanh(np.abs(t))
            reward += cos
        else:
            reward *= 5.0

        if self.reward_scale is not None:
            reward *= self.reward_scale / 5.0

        return reward

    def _load_model(self):
        """
        构建模型：将 peg 与 hole 放在桌面（arena）上，不再附加到末端执行器上。
        机械臂的夹爪由父类根据 gripper_types 创建。
        """
        super()._load_model()
        # 使用 TableArena（桌面）
        mujoco_arena = TableArena()
        mujoco_arena.set_origin([0, 0, 0])
  
        # 修改默认相机（保持与原实现接近）
        try:
            mujoco_arena.set_camera(
                camera_name="agentview",
                pos=[1.0666432116509934, 1.4903257668114777e-08, 2.0563394967349096],
                quat=[0.6530979871749878, 0.27104058861732483, 0.27104055881500244, 0.6530978679656982],
            )
        except Exception:
            pass

        # 初始化 peg 与 hole 对象（与原实现类似）
        self.hole = PlateWithHoleObject(name="hole")
        tex_attrib = {"type": "cube"}
        mat_attrib = {"texrepeat": "1 1", "specular": "0.4", "shininess": "0.1"}
        greenwood = CustomMaterial(
            texture="WoodGreen",
            tex_name="greenwood",
            mat_name="greenwood_mat",
            tex_attrib=tex_attrib,
            mat_attrib=mat_attrib,
        )
        self.peg = CylinderObject(
            name="peg",
            size_min=(self.peg_radius[0], self.peg_length),
            size_max=(self.peg_radius[1], self.peg_length),
            material=greenwood,
            rgba=[0, 1, 0, 1],
            joints="default",
        )

        # 获取对象 mjcf 元素
        hole_obj = self.hole.get_obj()
        hole_obj.set("quat", "0 0 0.707 0.707")
        hole_obj.set("pos", array_to_string([0, 0.13, 1]))
        peg_obj = self.peg.get_obj() 
        peg_obj.set("quat", "0 0 0.707 0.707")
        peg_obj.set("pos", array_to_string( [0, -0.13, 1]))

        # 将对象 append 到 arena 的 worldbody（放在桌面上，而非挂在末端）
        mujoco_arena.worldbody.append(hole_obj)
        mujoco_arena.worldbody.append(peg_obj)

        # 构建 task（arena + robot models）
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
        )

        # 合并 assets
        self.model.merge_assets(self.hole)
        self.model.merge_assets(self.peg)


    def _setup_references(self):
        super()._setup_references()
        # 获取 body id（与原实现相同）
        self.hole_body_id = self.sim.model.body_name2id(self.hole.root_body)
        self.peg_body_id = self.sim.model.body_name2id(self.peg.root_body)
        self.joint_names = self.sim.model.joint_names
        self.robot0_joint_ids = [self.sim.model.joint_name2id(name) for name in self.joint_names if name.startswith("robot0_")]
        self.robot1_joint_ids = [self.sim.model.joint_name2id(name) for name in self.joint_names if name.startswith("robot1_")]

    def _setup_observables(self):
        # observables = super()._setup_observables()
        observables = OrderedDict()

        if self.use_object_obs:
            if self.env_configuration == "single-robot":
                pf0 = self.robots[0].robot_model.naming_prefix + "left_"
                pf1 = self.robots[0].robot_model.naming_prefix + "right_"
            else:
                pf0 = self.robots[0].robot_model.naming_prefix
                pf1 = self.robots[1].robot_model.naming_prefix
            modality = "object"

            ##机器人状态## 
            @sensor(modality=modality)
            def robot0_joint_pos(obs_cache):
                return np.array(self.sim.data.qpos[[self.sim.model.jnt_qposadr[jid] for jid in self.robot0_joint_ids]])
            
            
            @sensor(modality=modality)
            def robot0_joint_vel(obs_cache):
                return np.array(self.sim.data.qvel[[self.sim.model.jnt_dofadr[jid] for jid in self.robot0_joint_ids]])

            ##力传感器
            @sensor(modality=modality)
            def wrench0(obs_cache):
                f0 = np.array(self.sim.data.sensordata[self.sim.model.sensor_name2id("gripper0_left_force_ee"):])[:3]
                t0 = np.array(self.sim.data.sensordata[self.sim.model.sensor_name2id("gripper0_left_torque_ee"):])[:3]
                return np.concatenate([f0, t0])
            @sensor(modality=modality)
            def wrench1(obs_cache):
                f1 = np.array(self.sim.data.sensordata[self.sim.model.sensor_name2id("gripper0_right_force_ee"):])[:3]
                t1 = np.array(self.sim.data.sensordata[self.sim.model.sensor_name2id("gripper0_right_torque_ee"):])[:3]
                return np.concatenate([f1, t1])
             
             ##peg 和 hole的位姿
            # @sensor(modality=modality)
            # def hole_pos(obs_cache):
                # return np.array(self.sim.data.body_xpos[self.hole_body_id])
            # @sensor(modality=modality)
            # def hole_quat(obs_cache):
            #     return T.convert_quat(self.sim.data.body_xquat[self.hole_body_id], to="xyzw")
            # @sensor(modality=modality)
            # def peg_to_hole(obs_cache):
            #     return (
            #         obs_cache["hole_pos"] - np.array(self.sim.data.body_xpos[self.peg_body_id])
            #         if "hole_pos" in obs_cache
            #         else np.zeros(3)
            #     )
            # @sensor(modality=modality)
            # def peg_quat(obs_cache):
            #     return T.convert_quat(self.sim.data.body_xquat[self.peg_body_id], to="xyzw")
            # @sensor(modality=modality)
            # def angle(obs_cache):
            #     t, d, cos = self._compute_orientation()
            #     obs_cache["t"] = t
            #     obs_cache["d"] = d
            #     return cos
            # @sensor(modality=modality)
            # def t(obs_cache):
            #     return obs_cache["t"] if "t" in obs_cache else 0.0
            # @sensor(modality=modality)
            # def d(obs_cache):
            #     return obs_cache["d"] if "d" in obs_cache else 0.0
            @sensor(modality=modality)
            def peg_in_hole_pose(obs_cache):
                peg_in_hole = self._peg_pose_in_hole_frame()
                rel_pos = peg_in_hole[:3, 3]
                rel_quat = T.mat2quat(peg_in_hole[:3,:3])
                return np.concatenate([rel_pos,rel_quat])

            ##=====末端执行器信息 (用于 teleop) ====
            import scipy.spatial.transform as st
            
            # 左臂末端执行器位置
            @sensor(modality=modality)
            def left_eef_pos(obs_cache):
                try:
                    return np.array(self.sim.data.get_site_xpos("gripper0_left_eef"))
                except:
                    return np.zeros(3)
            l
            # 左臂末端执行器四元数 (xyzw 格式)
            @sensor(modality=modality)
            def left_eef_quat(obs_cache):
                try:
                    left_mat = self.sim.data.get_site_xmat("gripper0_left_eef").reshape((3, 3))
                    quat_xyzw = st.Rotation.from_matrix(left_mat).as_quat()
                    return np.array(quat_xyzw)
                except:
                    return np.array([0, 0, 0, 1])
            
            # 右臂末端执行器位置
            @sensor(modality=modality)
            def right_eef_pos(obs_cache):
                try:
                    return np.array(self.sim.data.get_site_xpos("gripper0_right_eef"))
                except:
                    return np.zeros(3)
            
            # 右臂末端执行器四元数 (xyzw 格式)
            @sensor(modality=modality)
            def right_eef_quat(obs_cache):
                try:
                    right_mat = self.sim.data.get_site_xmat("gripper0_right_eef").reshape((3, 3))
                    quat_xyzw = st.Rotation.from_matrix(right_mat).as_quat()
                    return np.array(quat_xyzw)
                except:
                    return np.array([0, 0, 0, 1])

            ##=====夹爪====
            @sensor(modality=modality)
            def gripper0_state(obs_cache):
                j1 = self.sim.model.joint_name2id("gripper0_right_finger_joint")
                # j2 = self.sim.model.joint_name2id("gripper0_right_finger2_joint")
                val = 0.5 * (self.sim.data.qpos[self.sim.model.jnt_qposadr[j1]] )
                            # self.sim.data.qpos[self.sim.model.jnt_qposadr[j2]])
                # 如果张开超过阈值则open=1，否则close=0
                return np.array([1.0 if val > 0.01 else 0.0])

            @sensor(modality=modality)
            def gripper1_state(obs_cache):
                j1 = self.sim.model.joint_name2id("gripper0_left_finger_joint")
                # j2 = self.sim.model.joint_name2id("gripper0_right_finger_joint2")
                val = 0.5 * (self.sim.data.qpos[self.sim.model.jnt_qposadr[j1]] )
                            # self.sim.data.qpos[self.sim.model.jnt_qposadr[j2]])
                return np.array([1.0 if val > 0.01 else 0.0])

             # === 降采样灰度视觉 ===
            @sensor(modality="vision")
            def low_freq_image(obs_cache):
                try:
                    img = self.sim.render(camera_name="frontview", width=64, height=64, depth=False)
                    gray = np.dot(img[..., :3], [0.299, 0.587, 0.114]) / 255.0
                    return gray.astype(np.float32)
                except:
                    return np.zeros((64, 64), dtype=np.float32)

            sensors = [robot0_joint_pos, robot0_joint_vel,
                       wrench0, wrench1,
                       peg_in_hole_pose,
                       gripper0_state, gripper1_state,
                       # 用于 teleop 的末端执行器观测
                       left_eef_pos, left_eef_quat,
                       right_eef_pos, right_eef_quat]
            names = [s.__name__ for s in sensors]

            for name, s in zip(names, sensors):
                observables[name] = Observable(name=name, sensor=s, sampling_rate=self.control_freq)
        # print(observables)  # 打印状态空间
        return observables
    def _reset_internal(self):
        """
        Resets simulation internal configurations.
        """
        super()._reset_internal()

    def _check_success(self):
        """
        Check if peg is successfully aligned and placed within the hole

        Returns:
            bool: True if peg is placed in hole correctly
        """
        t, d, cos = self._compute_orientation()

        return d < 0.06 and -0.12 <= t <= 0.14 and cos > 0.95

    def _compute_orientation(self):
        """
        Helper function to return the relative positions between the hole and the peg.
        In particular, the intersection of the line defined by the peg and the plane
        defined by the hole is computed; the parallel distance, perpendicular distance,
        and angle are returned.

        Returns:
            3-tuple:

                - (float): parallel distance-- 平行距离小于0.06
                - (float): perpendicular distance-- 垂直距离在【-0.12,0.14]之间
                - (float): angle -- 角度的cos大于0.95
        """
        peg_mat = self.sim.data.body_xmat[self.peg_body_id]
        peg_mat.shape = (3, 3)
        peg_pos = self.sim.data.body_xpos[self.peg_body_id]

        hole_pos = self.sim.data.body_xpos[self.hole_body_id]
        hole_mat = self.sim.data.body_xmat[self.hole_body_id]
        hole_mat.shape = (3, 3)

        v = peg_mat @ np.array([0, 0, 1])
        v = v / np.linalg.norm(v)
        center = hole_pos + hole_mat @ np.array([0.1, 0, 0])

        t = (center - peg_pos) @ v / (np.linalg.norm(v) ** 2)
        d = np.linalg.norm(np.cross(v, peg_pos - center)) / np.linalg.norm(v)

        hole_normal = hole_mat @ np.array([0, 0, 1])
        return (
            t,
            d,
            abs(np.dot(hole_normal, v) / np.linalg.norm(hole_normal) / np.linalg.norm(v)),
        )

    def _peg_pose_in_hole_frame(self):
        """
        A helper function that takes in a named data field and returns the pose of that
        object in the base frame.

        Returns:
            np.array: (4,4) matrix corresponding to the pose of the peg in the hole frame
        """
        # World frame
        peg_pos_in_world = self.sim.data.get_body_xpos(self.peg.root_body)
        peg_rot_in_world = self.sim.data.get_body_xmat(self.peg.root_body).reshape((3, 3))
        peg_pose_in_world = T.make_pose(peg_pos_in_world, peg_rot_in_world)

        # World frame
        hole_pos_in_world = self.sim.data.get_body_xpos(self.hole.root_body)
        hole_rot_in_world = self.sim.data.get_body_xmat(self.hole.root_body).reshape((3, 3))
        hole_pose_in_world = T.make_pose(hole_pos_in_world, hole_rot_in_world)

        world_pose_in_hole = T.pose_inv(hole_pose_in_world)

        peg_pose_in_hole = T.pose_in_A_to_pose_in_B(peg_pose_in_world, world_pose_in_hole)
        return peg_pose_in_hole
    
    def action_spec(self):
        """
        自定义动作空间：
        每个机械臂动作为 [Δx, Δy, Δz, Δqw, Δqx, Δqy, Δqz, M, D, K]
        Δ位置范围 ±0.05 m
        Δ姿态范围 ±0.1 rad
        阻抗参数 M, D, K 范围可按实际控制需要设定
        """
        
        delta_pos_range = 0.5
        delta_rot_range = 0.5
        gripper_range = 1.0

        # 假设阻抗参数范围
        M_range = [0.1, 5.0]
        D_range = [10.0, 200.0]
        K_range = [50.0, 1000.0]

        # 拼接单臂动作上下限 dim= 20 
        # low_arm = np.array([-delta_pos_range] * 3 + [-delta_rot_range] * 4 + [M_range[0], D_range[0], K_range[0]])
        # high_arm = np.array([delta_pos_range] * 3 + [delta_rot_range] * 4 + [M_range[1], D_range[1], K_range[1]])
        
        # 拼接单臂动作上下限 dim= 14
        low_arm = np.array([-delta_pos_range] * 3 + [-delta_rot_range] * 3 + [-gripper_range] )
        high_arm = np.array([delta_pos_range] * 3 + [delta_rot_range] * 3 + [gripper_range] )

        low = np.concatenate([low_arm,low_arm])
        high = np.concatenate([high_arm,high_arm])
        
        self._action_dim = low.shape[0]

        return low,high
    
    @property
    def action_dim(self):
        if not hasattr(self, "_action_dim"):
            self.action_spec()  # 确保 _action_dim 已初始化
        return self._action_dim  # 返回数值（20）
    
    
    # def step(self, action):
    #     left_act = action[:10]
    #     right_act = action[10:]

    #     # 自己定义控制逻辑，比如位置、姿态、阻抗映射
    #     self.left_arm.set_action(left_act)
    #     self.right_arm.set_action(right_act)

    #     return super().step(None)
        
    

if __name__ == "__main__":
    import time
    import robosuite
    from robosuite.wrappers import GymWrapper

    # 尝试载入 composite controller 配置（不同 robosuite 版本可能不同）
    try:
        # controller_config = robosuite.load_composite_controller_config(controller="robosuite/controllers/config/robots/default_RM75.json")
        controller_config = robosuite.load_composite_controller_config(controller="BASIC")

        
    except Exception:
        try:
            controller_config = robosuite.load_controller_config(default_controller="OSC_POSE")
        except Exception:
            controller_config = None

    env = suite.make(
        env_name = "TwoArmPegInHole2",
        robots="DualRM75",
        has_renderer=True,
        gripper_types=["PandaGripper","PandaGripper"],
        controller_configs = controller_config,
        has_offscreen_renderer=False,
        ignore_done=True,
        use_camera_obs=False,
        control_freq=20,
    )
    env.reset()
    env.viewer.set_camera(camera_id=-1)
    # print(env.action_spec)  #打印动作空间
    # sim = env.sim
    # model = env.sim.model
    # qpos = sim.data.qpos.copy()
    # qvel = sim.data.qvel.copy()
    # peg_pos = sim.data.get_body_xpos("peg_main")
    # hole_pos = sim.data.get_body_xpos("hole_main")
    # rel_pos = peg_pos - hole_pos
    # force = sim.data.sensordata.copy()
    # print("qpos:",qpos)
    # print("qvel:",qvel)
    # print("rel_pos:",rel_pos)
    # print("force:",force)
    # print("所有关节名")
    # pprint(model.joint_names)
    # print("\n每个joint在qpos中的起始索引 (model.jnt_qposadr):")
    # pprint(model.jnt_qposadr)

    # print("\n每个joint在qvel中的起始索引 (model.jnt_dofadr):")
    # pprint(model.jnt_dofadr)

    # sensor_names = model.sensor_names
    # print("所有传感器名称:", sensor_names)
    # print("Controller type:", env.robots.composite_controller.name)

    # do visualization
    # print(time.time())
    # 打印每个机器人的控制器动作切片与维度
    for i, robot in enumerate(env.robots):
        print(f"Robot[{i}] name:", robot.name)
        robot.print_action_info_dict()  # 会打印 action 维度与各 part 的起止索引

    # 打印每个机器人的复合控制器类型
    for i, robot in enumerate(env.robots):
        print(f"Robot[{i}] controller:", robot.composite_controller.name)

    # 查看环境动作空间
    low, high = env.action_spec()
    print("action dim:", low.shape[0], "low[:10]:", low[:10], "high[:10]:", high[:10])

    np.random.seed(int(time.time()))  
    for i in range(10000):
        start = time.time()
        

        low,high = env.action_spec()
        action = np.random.uniform(low,high)
        print("action:",action)
    
        obs, reward, done, _ = env.step(action)
        env.render()

        # limit frame rate if necessary
        elapsed = time.time() - start
        diff = 1 / 25 - elapsed
        if diff > 0:
            time.sleep(diff)

