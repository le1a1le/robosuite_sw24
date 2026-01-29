from collections import OrderedDict


import numpy as np
import robosuite as suite
import robosuite.utils.transform_utils as T
from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
from robosuite.models.arenas import TableArena

from robosuite.models.objects import PegObjectComposite
from robosuite.models.objects import HoleObjectComposite
import transforms3d as t3d
import time
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import UniformRandomSampler


class BimanualPegHole(TwoArmEnv):
    """
    This class corresponds to the lifting task for two robot arms.

    Args:
        robots (str or list of str): Specification for specific robot(s)
            Note: Must be either 2 robots or 1 bimanual robot!

        env_configuration (str): Specifies how to position the robots within the environment if two robots inputted. Can be either:

            :`'parallel'`: Sets up the two robots next to each other on the -x side of the table
            :`'opposed'`: Sets up the two robots opposed from each others on the opposite +/-y sides of the table.

        Note that "default" "opposed" if two robots are used.

        controller_configs (str or list of dict): If set, contains relevant controller parameters for creating a
            custom controller. Else, uses the default controller for this specific task. Should either be single
            dict if same controller is to be used for all robots or else it should be a list of the same length as
            "robots" param

        gripper_types (str or list of str): type of gripper, used to instantiate
            gripper models from gripper factory. Default is "default", which is the default grippers(s) associated
            with the robot(s) the 'robots' specification. None removes the gripper, and any other (valid) model
            overrides the default gripper. Should either be single str if same gripper type is to be used for all
            robots or else it should be a list of the same length as "robots" param

        initialization_noise (dict or list of dict): Dict containing the initialization noise parameters.
            The expected keys and corresponding value types are specified below:

            :`'magnitude'`: The scale factor of uni-variate random noise applied to each of a robot's given initial
                joint positions. Setting this value to `None` or 0.0 results in no noise being applied.
                If "gaussian" type of noise is applied then this magnitude scales the standard deviation applied,
                If "uniform" type of noise is applied then this magnitude sets the bounds of the sampling range
            :`'type'`: Type of noise to apply. Can either specify "gaussian" or "uniform"

            Should either be single dict if same noise value is to be used for all robots or else it should be a
            list of the same length as "robots" param

            :Note: Specifying "default" will automatically use the default noise settings.
                Specifying None will automatically create the required dict with "magnitude" set to 0.0.

        table_full_size (3-tuple): x, y, and z dimensions of the table.

        table_friction (3-tuple): the three mujoco friction parameters for
            the table.

        use_camera_obs (bool): if True, every observation includes rendered image(s)

        use_object_obs (bool): if True, include object (cube) information in
            the observation.

        reward_scale (None or float): Scales the normalized reward function by the amount specified.
            If None, environment reward remains unnormalized

        reward_shaping (bool): if True, use dense rewards.

        placement_initializer (ObjectPositionSampler): if provided, will
            be used to place objects on every reset, else a UniformRandomSampler
            is used by default.

        has_renderer (bool): If true, render the simulation state in
            a viewer instead of headless mode.

        has_offscreen_renderer (bool): True if using off-screen rendering

        render_camera (str): Name of camera to render if `has_renderer` is True. Setting this value to 'None'
            will result in the default angle being applied, which is useful as it can be dragged / panned by
            the user using the mouse

        render_collision_mesh (bool): True if rendering collision meshes in camera. False otherwise.

        render_visual_mesh (bool): True if rendering visual meshes in camera. False otherwise.

        render_gpu_device_id (int): corresponds to the GPU device id to use for offscreen rendering.
            Defaults to -1, in which case the device will be inferred from environment variables
            (GPUS or CUDA_VISIBLE_DEVICES).

        control_freq (float): how many control signals to receive in every second. This sets the amount of
            simulation time that passes between every action input.

        lite_physics (bool): Whether to optimize for mujoco forward and step calls to reduce total simulation overhead.
            Set to False to preserve backward compatibility with datasets collected in robosuite <= 1.4.1.

        horizon (int): Every episode lasts for exactly @horizon timesteps.

        ignore_done (bool): True if never terminating the environment (ignore @horizon).

        hard_reset (bool): If True, re-loads model, sim, and render object upon a reset call, else,
            only calls sim.reset and resets all robosuite-internal variables

        camera_names (str or list of str): name of camera to be rendered. Should either be single str if
            same name is to be used for all cameras' rendering or else it should be a list of cameras to render.

            :Note: At least one camera must be specified if @use_camera_obs is True.

            :Note: To render all robots' cameras of a certain type (e.g.: "robotview" or "eye_in_hand"), use the
                convention "all-{name}" (e.g.: "all-robotview") to automatically render all camera images from each
                robot's camera list).

        camera_heights (int or list of int): height of camera frame. Should either be single int if
            same height is to be used for all cameras' frames or else it should be a list of the same length as
            "camera names" param.

        camera_widths (int or list of int): width of camera frame. Should either be single int if
            same width is to be used for all cameras' frames or else it should be a list of the same length as
            "camera names" param.

        camera_depths (bool or list of bool): True if rendering RGB-D, and RGB otherwise. Should either be single
            bool if same depth setting is to be used for all cameras or else it should be a list of the same length as
            "camera names" param.

        camera_segmentations (None or str or list of str or list of list of str): Camera segmentation(s) to use
            for each camera. Valid options are:

                `None`: no segmentation sensor used
                `'instance'`: segmentation at the class-instance level
                `'class'`: segmentation at the class level
                `'element'`: segmentation at the per-geom level

            If not None, multiple types of segmentations can be specified. A [list of str / str or None] specifies
            [multiple / a single] segmentation(s) to use for all cameras. A list of list of str specifies per-camera
            segmentation setting(s) to use.

    Raises:
        ValueError: [Invalid number of robots specified]
        ValueError: [Invalid env configuration]
        ValueError: [Invalid robots for specified env configuration]
    """

    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        initialization_noise="default",
        table_full_size=(0.8, 0.8, 0.05),
        table_friction=(1.0, 5e-3, 1e-4),
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        placement_initializer=None,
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
        camera_segmentations=None,  # {None, instance, class, element}
        renderer="mjviewer",
        renderer_config=None,
    ):
        # settings for table top
        self.table_full_size = table_full_size
        self.table_friction = table_friction
        self.table_offset = np.array((0, 0, 0.8))

        # reward configuration
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping

        # whether to use ground-truth object states
        self.use_object_obs = use_object_obs

        # object placement initializer
        self.placement_initializer = placement_initializer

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
        """
        Bimanual peg-in-hole reward (DualUR5e single-robot):
        - Right gripper grasps hole (or its handle region)
        - Left gripper grasps peg
        - Then reduce peg-center to hole-center distance and align axes
        """
        # lazy init
        if not hasattr(self, "_prev_peg_hole_dist"):
            self._prev_peg_hole_dist = None

       
        # lazy init for debug printing
        if not hasattr(self, "_last_debug_print_time"):
            self._last_debug_print_time = time.time()
    
        # --- resolve grippers (single-robot bimanual) ---
        g_right = self.robots[0].gripper["right"]
        g_left = self.robots[0].gripper["left"]

        # --- key sites (strings) ---
        peg_site = self.peg.important_sites["obj"]              # -> "peg_default_site"
        hole_center_site = self.hole.important_sites["center"]  # -> "hole_center"
        hole_handle_site = self.hole.important_sites["handle"]  # -> "hole_handle"

        # --- reaching terms (always on) ---
        d_left_to_peg = self._gripper_to_target(g_left, peg_site, target_type="site", return_distance=True)  # 左gripper到peg的距离
        d_right_to_handle = self._gripper_to_target(g_right, hole_handle_site, target_type="site", return_distance=True) #右gripper到hole_handle的距离

        # # === DEBUG PRINTING (每秒一次) ===
        # current_time = time.time()
        # if current_time - self._last_debug_print_time >= 1.0:
        #     # peg pose (body)
        #     peg_pos = self.sim.data.body_xpos[self.peg_id].copy()
        #     peg_quat_wxyz = self.sim.data.body_xquat[self.peg_id].copy()
        #     peg_quat_xyzw = T.convert_quat(peg_quat_wxyz, to="xyzw")
            
        #     # hole pose (body)
        #     hole_pos = self.sim.data.body_xpos[self.hole_id].copy()
        #     hole_quat_wxyz = self.sim.data.body_xquat[self.hole_id].copy()
        #     hole_quat_xyzw = T.convert_quat(hole_quat_wxyz, to="xyzw")
            
        #     # peg default_site pose
        #     peg_site_pos = np.array(self.sim.data.get_site_xpos(peg_site))
        #     peg_site_quat_wxyz = self.sim.data.get_site_xquat(peg_site)
        #     peg_site_quat_xyzw = T.convert_quat(peg_site_quat_wxyz, to="xyzw") if peg_site_quat_wxyz is not None else np.array([0,0,0,1])
            
        #     # hole center_site pose
        #     hole_center_pos = np.array(self.sim.data.get_site_xpos(hole_center_site))
        #     hole_center_quat_wxyz = self.sim.data.get_site_xquat(hole_center_site)
        #     hole_center_quat_xyzw = T.convert_quat(hole_center_quat_wxyz, to="xyzw") if hole_center_quat_wxyz is not None else np.array([0,0,0,1])
            
        #     # left gripper grip_site pose
        #     left_grip_site = g_left.important_sites["grip_site"]
        #     left_grip_pos = np.array(self.sim.data.get_site_xpos(left_grip_site))
        #     left_grip_quat_wxyz = self.sim.data.get_site_xquat(left_grip_site)
        #     left_grip_quat_xyzw = T.convert_quat(left_grip_quat_wxyz, to="xyzw") if left_grip_quat_wxyz is not None else np.array([0,0,0,1])
            
        #     # right gripper grip_site pose
        #     right_grip_site = g_right.important_sites["grip_site"]
        #     right_grip_pos = np.array(self.sim.data.get_site_xpos(right_grip_site))
        #     right_grip_quat_wxyz = self.sim.data.get_site_xquat(right_grip_site)
        #     right_grip_quat_xyzw = T.convert_quat(right_grip_quat_wxyz, to="xyzw") if right_grip_quat_wxyz is not None else np.array([0,0,0,1])
    

        #     print("\n" + "="*80)
        #     print(f"[DEBUG] Time: {current_time:.2f}s")
        #     print(f"  PEG (body):")
        #     print(f"    pos: [{peg_pos[0]:.4f}, {peg_pos[1]:.4f}, {peg_pos[2]:.4f}]")
        #     print(f"    quat(xyzw): [{peg_quat_xyzw[0]:.4f}, {peg_quat_xyzw[1]:.4f}, {peg_quat_xyzw[2]:.4f}, {peg_quat_xyzw[3]:.4f}]")
        #     print(f"  HOLE (body):")
        #     print(f"    pos: [{hole_pos[0]:.4f}, {hole_pos[1]:.4f}, {hole_pos[2]:.4f}]")
        #     print(f"    quat(xyzw): [{hole_quat_xyzw[0]:.4f}, {hole_quat_xyzw[1]:.4f}, {hole_quat_xyzw[2]:.4f}, {hole_quat_xyzw[3]:.4f}]")
        #     print(f"  PEG default_site:")
        #     print(f"    pos: [{peg_site_pos[0]:.4f}, {peg_site_pos[1]:.4f}, {peg_site_pos[2]:.4f}]")
        #     print(f"    quat(xyzw): [{peg_site_quat_xyzw[0]:.4f}, {peg_site_quat_xyzw[1]:.4f}, {peg_site_quat_xyzw[2]:.4f}, {peg_site_quat_xyzw[3]:.4f}]")
        #     print(f"  HOLE center_site:")
        #     print(f"    pos: [{hole_center_pos[0]:.4f}, {hole_center_pos[1]:.4f}, {hole_center_pos[2]:.4f}]")
        #     print(f"    quat(xyzw): [{hole_center_quat_xyzw[0]:.4f}, {hole_center_quat_xyzw[1]:.4f}, {hole_center_quat_xyzw[2]:.4f}, {hole_center_quat_xyzw[3]:.4f}]")
        #     print(f"  LEFT gripper grip_site:")
        #     print(f"    pos: [{left_grip_pos[0]:.4f}, {left_grip_pos[1]:.4f}, {left_grip_pos[2]:.4f}]")
        #     print(f"    quat(xyzw): [{left_grip_quat_xyzw[0]:.4f}, {left_grip_quat_xyzw[1]:.4f}, {left_grip_quat_xyzw[2]:.4f}, {left_grip_quat_xyzw[3]:.4f}]")
        #     print(f"  RIGHT gripper grip_site:")
        #     print(f"    pos: [{right_grip_pos[0]:.4f}, {right_grip_pos[1]:.4f}, {right_grip_pos[2]:.4f}]")
        #     print(f"    quat(xyzw): [{right_grip_quat_xyzw[0]:.4f}, {right_grip_quat_xyzw[1]:.4f}, {right_grip_quat_xyzw[2]:.4f}, {right_grip_quat_xyzw[3]:.4f}]")
        #     print(f"  DISTANCES:")
        #     print(f"    left_gripper -> peg_default_site: {d_left_to_peg:.4f} m")
        #     print(f"    right_gripper -> hole_handle_site: {d_right_to_handle:.4f} m")
        #     print("="*80 + "\n")
        
        #     self._last_debug_print_time = current_time

        # smooth shaping
        r_reach = 0.25 * (1.0 - np.tanh(10.0 * d_left_to_peg)) + 0.25 * (1.0 - np.tanh(10.0 * d_right_to_handle))

        # --- grasp detection (robosuite-standard) ---
        # peg: use its contact geoms
        left_grasp_peg = self._check_grasp(gripper=g_left, object_geoms=self.peg)

        # hole: start with whole hole body (simplest); later你也可以只给 handle 那块 geoms
        right_grasp_hole = self._check_grasp(gripper=g_right, object_geoms=self.hole)

        r_grasp = 0.2 * float(left_grasp_peg) + 0.2 * float(right_grasp_hole)

        # --- insertion shaping (only when both grasped) ---
        peg_center = np.array(self.sim.data.get_site_xpos(peg_site))
        hole_center = np.array(self.sim.data.get_site_xpos(hole_center_site))
        dist = float(np.linalg.norm(peg_center - hole_center))

        r_close = 0.0
        if left_grasp_peg and right_grasp_hole and self._prev_peg_hole_dist is not None:
            # reward progress (distance decreases)
            r_close = 2.0 * (self._prev_peg_hole_dist - dist)

        # --- axis alignment shaping (mild, also gated) ---
        # use body quats (xyzw) for peg/hole
        peg_quat = T.convert_quat(self.sim.data.body_xquat[self.peg_id], to="xyzw")
        hole_quat = T.convert_quat(self.sim.data.body_xquat[self.hole_id], to="xyzw")
        peg_R = T.quat2mat(peg_quat)    # quat2mat expects (x,y,z,w)
        hole_R = T.quat2mat(hole_quat)

        peg_z = peg_R[:, 2]
        hole_z = hole_R[:, 2]
        align = float(np.clip(np.abs(np.dot(peg_z, hole_z)), 0.0, 1.0))  # 1 is best

        r_align = 0.0
        if left_grasp_peg and right_grasp_hole:
            r_align = 0.2 * align

        # --- success bonus ---
        r_success = 0.0
        if self._check_success():
            r_success = 5.0

        # --- optional action penalty ---
        r_act = 0.0
        if action is not None:
            r_act = -1e-4 * float(np.sum(np.square(action)))

        # update prev dist
        self._prev_peg_hole_dist = dist

        reward = r_reach + r_grasp + r_close + r_align + r_success + r_act

        # optional scaling
        if self.reward_scale is not None:
            # keep it roughly within [0, reward_scale]
            reward *= float(self.reward_scale)

        return float(reward)


    def _check_success(self, pos_tolerance=0.005, align_tolerance_deg=10.0, hold_steps=25):
        """
        Success if peg_center is close to hole_center (+ optional axis alignment),
        and holds for hold_steps consecutive steps.
        """
        if not hasattr(self, "_success_steps"):
            self._success_steps = 0

        peg_site = self.peg.important_sites["obj"]              # "peg_default_site"
        hole_center_site = self.hole.important_sites["center"]  # "hole_center"

        peg_center = np.array(self.sim.data.get_site_xpos(peg_site))
        hole_center = np.array(self.sim.data.get_site_xpos(hole_center_site))

        dist = float(np.linalg.norm(peg_center - hole_center))
        pos_ok = dist < float(pos_tolerance)

        # alignment check (optional but recommended)
        peg_quat = T.convert_quat(self.sim.data.body_xquat[self.peg_id], to="xyzw")
        hole_quat = T.convert_quat(self.sim.data.body_xquat[self.hole_id], to="xyzw")
        peg_R = T.quat2mat(peg_quat)
        hole_R = T.quat2mat(hole_quat)

        peg_z = peg_R[:, 2]
        hole_z = hole_R[:, 2]
        cosang = float(np.clip(np.abs(np.dot(peg_z, hole_z)), 0.0, 1.0))
        cos_tol = float(np.cos(np.deg2rad(align_tolerance_deg)))
        align_ok = cosang > cos_tol

        success_now = pos_ok and align_ok

        if success_now:
            self._success_steps += 1
        else:
            self._success_steps = 0

        return self._success_steps >= int(hold_steps)
            


    def _load_model(self):
        """
        Loads an xml model, puts it in self.model
        """
        super()._load_model()
        # load model for table top workspace
        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )

        # Arena always gets set to zero origin
        mujoco_arena.set_origin([0, 0, 0])

        # initialize objects of interest
      
        self.peg = PegObjectComposite(name="peg")
        self.hole = HoleObjectComposite(name="hole")
        


    
    
        self.placement_initializer_hole = UniformRandomSampler(
            name="ObjectSampler",
            mujoco_objects=[self.hole],
            x_range=[-0.05, 0.05],
            y_range=[0.05, 0.15],
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=True,
            reference_pos=self.table_offset,
            z_offset=0.01,
            rotation=(-np.pi,-np.pi/6.0),
        )

        self.placement_initializer_peg = UniformRandomSampler(
            name="ObjectSampler",
            mujoco_objects=[self.peg],
            x_range=[-0.05, 0.05],
            y_range=[-0.15, -0.05],
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=True,
            reference_pos=self.table_offset,
            z_offset=0.01,
            rotation=(np.pi + -np.pi / 3, np.pi + np.pi / 3),
        )

        # task includes arena, robot, and objects of interest
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.peg,self.hole],
        )

    def _setup_references(self):
        """
        Sets up references to important components. A reference is typically an
        index or a list of indices that point to the corresponding elements
        in a flatten array, which is how MuJoCo stores physical simulation data.
        """
        super()._setup_references()

        self.table_top_id = self.sim.model.site_name2id("table_top")
        self.peg_id = self.sim.model.body_name2id(self.peg.root_body)
        self.hole_id = self.sim.model.body_name2id(self.hole.root_body)
        self.hole_center_id = self.sim.model.site_name2id(self.hole.important_sites["center"])
        self.hole_handle_id = self.sim.model.site_name2id(self.hole.important_sites["handle"])

    def _setup_observables(self):
        """
        Sets up observables to be used for this environment. Creates object-based observables if enabled

        Returns:
            OrderedDict: Dictionary mapping observable names to its corresponding Observable object
        """
        observables = super()._setup_observables()

        # low-level object information
        if self.use_object_obs:
            modality = "object"

            # position and rotation of object

            @sensor(modality=modality)
            def peg_pos(obs_cache):
                return np.array(self.sim.data.body_xpos[self.peg_id])
            @sensor(modality=modality)
            def hole_pos(obs_cache):
                return np.array(self.sim.data.body_xpos[self.hole_id])

            @sensor(modality=modality)
            def peg_quat(obs_cache):
                return T.convert_quat(self.sim.data.body_xquat[self.peg_id], to="xyzw")
            @sensor(modality=modality)
            def hole_quat(obs_cache):
                return T.convert_quat(self.sim.data.body_xquat[self.hole_id], to="xyzw")

            @sensor(modality=modality)
            def hole_handle_xpos(obs_cache):
                return np.array(self.sim.data.site_xpos[self.hole_handle_id])

            @sensor(modality=modality)
            def hole_center_xpos(obs_cache):
                return np.array(self.sim.data.site_xpos[self.hole_center_id])

            sensors = [ peg_pos ,hole_pos,peg_quat,hole_quat, hole_handle_xpos,hole_center_xpos]
            names = [s.__name__ for s in sensors]

            arm_sensor_fns = []
         
            # If single-robot, we only have one robot. gripper 0 is always right and gripper 1 is always left
            pf0 = self.robots[0].robot_model.naming_prefix + "right_"
            pf1 = self.robots[0].robot_model.naming_prefix + "left_"
            prefixes = [pf0, pf1]
            arm_sensor_fns = [
                self._get_obj_eef_sensor(full_pf, f"handle{i}_xpos", f"gripper{i}_to_handle{i}", modality)
                for i, full_pf in enumerate(prefixes)
            ]


            sensors += arm_sensor_fns
            names += [s.__name__ for s in arm_sensor_fns]

            # Create observables
            for name, s in zip(names, sensors):
                observables[name] = Observable(
                    name=name,
                    sensor=s,
                    sampling_rate=self.control_freq,
                )

        return observables

    def _reset_internal(self):
        """
        Resets simulation internal configurations.
        """
        super()._reset_internal()

        # Reset all object positions using initializer sampler if we're not directly loading from an xml
        if not self.deterministic_reset:

            # Sample from the placement initializer for all objects
            object_placements_peg = self.placement_initializer_peg.sample()
            object_placements_hole = self.placement_initializer_hole.sample()
            # Loop through all objects and reset their positions
            for obj_pos, obj_quat, obj in object_placements_peg.values():
                self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([np.array(obj_pos), np.array(obj_quat)]))
            for obj_pos, obj_quat, obj in object_placements_hole.values():
                self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([np.array(obj_pos), np.array(obj_quat)]))
        
         
    def visualize(self, vis_settings):
        """
        In addition to super call, visualize gripper site proportional to the distance to each handle.

        Args:
            vis_settings (dict): Visualization keywords mapped to T/F, determining whether that specific
                component should be visualized. Should have "grippers" keyword as well as any other relevant
                options specified.
        """
        # Run superclass method first
        super().visualize(vis_settings=vis_settings)

        # Color the gripper visualization site according to its distance to each handle
        if vis_settings["grippers"]:
            handles = [self.hole.important_sites["handle"]]
            grippers = (
                [self.robots[0].gripper[arm] for arm in self.robots[0].arms]
                if self.env_configuration == "single-robot"
                else [robot.gripper for robot in self.robots]
            )
            for gripper, handle in zip(grippers, handles):
                self._visualize_gripper_to_target(gripper=gripper, target=handle, target_type="site")



    @property
    def _handle0_xpos(self):
        """
        Grab the position of the left (blue) hammer handle.

        Returns:
            np.array: (x,y,z) position of handle
        """
        return self.sim.data.site_xpos[self.handle0_site_id]

    @property
    def _handle1_xpos(self):
        """
        Grab the position of the right (green) hammer handle.

        Returns:
            np.array: (x,y,z) position of handle
        """
        return self.sim.data.site_xpos[self.handle1_site_id]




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
        env_name = "BimanualPegHole",
        robots="DualUR5e",
        has_renderer=True,
        gripper_types=["PGI40Gripper","PGI40Gripper"],
        controller_configs = controller_config,
        has_offscreen_renderer=False,
        ignore_done=True,
        use_camera_obs=False,
        control_freq=20,
    )
    env.reset()
    env.viewer.set_camera(camera_id=-1)
    
    # 打印每个机器人的控制器动作切片与维度
    for i, robot in enumerate(env.robots):
        print(f"Robot[{i}] name:", robot.name)
        robot.print_action_info_dict()  # 会打印 action 维度与各 part 的起止索引

    # 打印每个机器人的复合控制器类型
    for i, robot in enumerate(env.robots):
        print(f"Robot[{i}] controller:", robot.composite_controller.name)

    # 查看环境动作空间
    low, high = env.action_spec
    print("action dim:", low.shape[0], "low[:10]:", low[:10], "high[:10]:", high[:10])

    np.random.seed(int(time.time()))  
    for i in range(10000):
        start = time.time()
        
        low,high = env.action_spec
        action = np.zeros(low.shape[0])
        # print("action:",action)
    
        obs, reward, done, _ = env.step(action)
        env.render()

        # limit frame rate if necessary
        elapsed = time.time() - start
        diff = 1 / 25 - elapsed
        if diff > 0:
            time.sleep(diff)