"""
A script to collect a batch of human demonstrations.

The demonstrations can be played back using the `playback_demonstrations_from_hdf5.py` script.
"""

import argparse
import datetime
import json
import os
import pickle
import time
from collections import OrderedDict
from glob import glob
from pathlib import Path

import h5py
import numpy as np

import robosuite as suite
from robosuite.controllers import load_composite_controller_config,load_part_controller_config
from robosuite.controllers.composite.composite_controller import WholeBody
import robosuite.utils.transform_utils as T
from robosuite.wrappers import CustomObsActWrapper, DataCollectionWrapper, VisualizationWrapper


def _get_parts_poses_14(env) -> np.ndarray:
    """
    返回 14D parts_poses，确保永远非空（否则后续 zarr pipeline 会因为 parts_poses shape=0 报错）。

    - Lift: 使用 cube pose (7D) + 0 填充 (7D) => 14D
    - 其他环境: 返回全 0
    """
    # Lift 环境里有 cube_body_id
    try:
        if hasattr(env, "cube_body_id"):
            pos = np.array(env.sim.data.body_xpos[env.cube_body_id], dtype=np.float32)
            quat = T.convert_quat(
                np.array(env.sim.data.body_xquat[env.cube_body_id], dtype=np.float32), to="xyzw"
            ).astype(np.float32)
            obj_pose7 = np.concatenate([pos, quat], axis=0)
            return np.concatenate([obj_pose7, np.zeros((7,), dtype=np.float32)], axis=0)
    except Exception:
        pass

    return np.zeros((14,), dtype=np.float32)


def _get_robot_state_dict(robot, arm) -> dict:
    """
    组装 process_pickles.py 期望的 robot_state dict keys:
    ee_pos, ee_quat(xyzw), ee_pos_vel, ee_ori_vel, gripper_width
    """
    # eef pos/quat（world frame）
    ee_pos = np.array(robot.sim.data.site_xpos[robot.eef_site_id[arm]], dtype=np.float32)
    ee_quat = T.mat2quat(
        robot.sim.data.site_xmat[robot.eef_site_id[arm]].reshape(3, 3)
    ).astype(np.float32)  # xyzw

    # eef vel（优先用 robosuite 内部计算的末端速度；失败就置 0）
    try:
        ee_pos_vel = np.array(robot._hand_vel[arm], dtype=np.float32)
        ee_ori_vel = np.array(robot._hand_ang_vel[arm], dtype=np.float32)
    except Exception:
        ee_pos_vel = np.zeros((3,), dtype=np.float32)
        ee_ori_vel = np.zeros((3,), dtype=np.float32)

    # gripper width（用 gripper joint qpos 求和近似；失败就置 0）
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
        "gripper_width": gripper_width,
    }


def _save_srcbc_raw_pkl(traj: dict, out_dir: Path, prefix: str = "robosuite") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    t1, t2 = str(time.time()).split(".")
    out_path = out_dir / f"{prefix}_{t1}_{t2}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(traj, f)
    print(f"[SRC_BC] wrote raw trajectory pkl -> {out_path}")
    return out_path

def _render_rgb(env, camera_name: str, h: int = 240, w: int = 320) -> np.ndarray:
    try:
        img = env.sim.render(camera_name=camera_name, width=w, height=h, depth=False)
        # 保证 dtype / shape
        img = np.asarray(img, dtype=np.uint8)
        if img.shape != (h, w, 3):
            img = img.reshape(h, w, 3)
        return img
    except Exception:
        return np.zeros((h, w, 3), dtype=np.uint8)

def collect_human_trajectory(env, device, arm, max_fr):
    """
    Use the device (keyboard or SpaceNav 3D mouse) to collect a demonstration.
    The rollout trajectory is saved to files in npz format.
    Modify the DataCollectionWrapper wrapper to add new fields or change data formats.

    Args:
        env (MujocoEnv): environment to control
        device (Device): to receive controls from the device
        arms (str): which arm to control (eg bimanual) 'right' or 'left'
        max_fr (int): if specified, pause the simulation whenever simulation runs faster than max_fr
    """

    env.reset()
    env.render()

    traj_obs = []
    traj_actions = []
    # For deterministic / high-fidelity playback:
    # - robosuite_env_actions: the exact action vector sent into env.step() each timestep (controller input space)
    # - sim_state: qpos/qvel snapshot right after controller warmup (same initial condition for deltas)
    traj_robosuite_env_actions = []
    traj_sim_state = None
    # Optional debug / alternative replay path (normalized controller inputs)
    traj_norm_delta7 = []
    traj_rewards = []
    traj_success = 0


    task_completion_hold_count = -1  # counter to collect 10 timesteps after reaching goal
    device.start_control()

    for robot in env.robots:
        robot.print_action_info_dict()
    
    # Initialize controller goals by sending zero actions
    # This ensures controllers track current position when no input is provided
    print("Initializing controllers...")
    for _ in range(5):  # Send a few zero actions to initialize
        env_actions = []
        for robot in env.robots:
            zero_action_dict = {}
            for arm in robot.arms:
                # Check controller type to determine action dimension
                if hasattr(robot.part_controllers[arm], 'control_dim'):
                    action_dim = robot.part_controllers[arm].control_dim
                else:
                    action_dim = 6  # Default for OSC_POSE
                zero_action_dict[arm] = np.zeros(action_dim)
                zero_action_dict[f"{arm}_gripper"] = np.zeros(robot.gripper[arm].dof)
            env_actions.append(robot.create_action_vector(zero_action_dict))
        env_action = np.concatenate(env_actions)
        env.step(env_action)
    print("Controllers initialized.")

    # ====== Snapshot sim state after warmup (for deterministic playback) ======
    # NOTE: storing only cube pose / ee pose is not enough; we need mujoco qpos/qvel.
    try:
        traj_sim_state = {
            "qpos": env.sim.data.qpos.copy().astype(np.float32),
            "qvel": env.sim.data.qvel.copy().astype(np.float32),
        }
    except Exception as e:
        print(f"[WARN] Failed to snapshot sim_state (qpos/qvel): {e}")
        traj_sim_state = None

    # Keep track of prev gripper actions when using since they are position-based and must be maintained when arms switched
    # Use OrderedDict to ensure consistent order matching _action_split_indexes
    all_prev_gripper_actions = [
        OrderedDict([
            (f"{robot_arm}_gripper", np.repeat([0], robot.gripper[robot_arm].dof))
            for robot_arm in robot.arms
            if robot.gripper[robot_arm].dof > 0
        ])
        for robot in env.robots
    ]

    # Loop until we get a reset from the input or the task completes
    while True:
        start = time.time()


        # Get the newest action
        input_ac_dict = device.input2action()

        # If action is none, then this a reset so we should break
        if input_ac_dict is None:
            break
        # Set active robot
        active_robot = env.robots[device.active_robot]
        active_arm = device.active_arm

        from copy import deepcopy

       
        

        action_dict = deepcopy(input_ac_dict)  # {}
        # set arm actions
        for arm in active_robot.arms:
            if isinstance(active_robot.composite_controller, WholeBody):  # input type passed to joint_action_policy
                controller_input_type = active_robot.composite_controller.joint_action_policy.input_type
          
            else:
                controller_input_type = active_robot.part_controllers[arm].input_type
        
    
            if controller_input_type == "delta":
                action_dict[arm] = input_ac_dict[f"{arm}_delta"]
            elif controller_input_type == "absolute":
                action_dict[arm] = input_ac_dict[f"{arm}_abs"]
            else:
                raise ValueError

        # Maintain gripper state for each robot but only update the active robot with action
        env_action = [robot.create_action_vector(all_prev_gripper_actions[i]) for i, robot in enumerate(env.robots)]
        env_action[device.active_robot] = active_robot.create_action_vector(action_dict)
        env_action = np.concatenate(env_action)
        # Save the exact env_action we will execute this timestep (best for replay)
        traj_robosuite_env_actions.append(env_action.copy().astype(np.float32))

        # ====== 额外：按 src_BC/process_pickles.py 的格式记录 (obs, action) ======
        # 要求：动作 8D (Δpos3 + Δquat4(xyzw) + gripper1)，观测包含 robot_state(dict) + parts_poses(14D) + color_image1/2
        controller = active_robot.part_controllers[active_arm]
        if controller.name != "OSC_QUAT":
            raise RuntimeError(
                f"要直接对接 src_BC/data_processing/process_pickles.py，请使用 OSC_QUAT 控制器。"
                f"当前 active_arm={active_arm}, controller={controller.name}"
            )
        cam_external = "agentview"
        cam_wrist = "robot0_eye_in_hand"
        # 1) observation（无图像也必须给 shape 对齐的假图像，避免 process_pickles 报错）
        obs_step = {
            "color_image1": _render_rgb(env, cam_wrist),
            "color_image2": _render_rgb(env, cam_external),
            "robot_state": _get_robot_state_dict(active_robot, active_arm),
            "parts_poses": _get_parts_poses_14(env),
        }
        traj_obs.append(obs_step)

        # 2) action：从 device 输出的 delta7（归一化空间）转换成物理尺度，再拼成 8D
        norm_delta7 = np.array(input_ac_dict[f"{active_arm}_delta"], dtype=np.float32)
        if norm_delta7.shape[0] != 7:
            raise RuntimeError(f"OSC_QUAT 期望 7D delta，但拿到 shape={norm_delta7.shape}")
        # Save normalized controller input too (useful if env_action isn't available / for debugging)
        traj_norm_delta7.append(norm_delta7.copy().astype(np.float32))
        scaled7 = controller.scale_action(norm_delta7.copy()).astype(np.float32) #已经保存成了物理单位delta
        # 规范化四元数（xyzw）
        q = scaled7[3:7]
        qn = np.linalg.norm(q)
        if qn < 1e-8:
            q = np.array([0, 0, 0, 1], dtype=np.float32)
        else:
            q = (q / qn).astype(np.float32)

        grip_sign = 1.0 if device.grasp else -1.0
        action8 = np.concatenate([scaled7[:3], q, np.array([grip_sign], dtype=np.float32)], axis=0)
        traj_actions.append(action8.astype(np.float32)) 
        traj_rewards.append(0.0)

        if hasattr(env, "_check_success") and env._check_success():
            traj_success = 1

        # 在第 93 行后添加调试信息
        # Only print debug info when active_arm changes or gripper action is non-zero
        if hasattr(collect_human_trajectory, '_last_active_arm'):
            if collect_human_trajectory._last_active_arm != device.active_arm:
                print(f"\n=== Switched to arm: {device.active_arm} (index: {device.active_arm_index}) ===")
        else:
            collect_human_trajectory._last_active_arm = device.active_arm
            print(f"\n=== Initial active arm: {device.active_arm} (index: {device.active_arm_index}) ===")
        
        # Update last active arm
        collect_human_trajectory._last_active_arm = device.active_arm
        
        # Update gripper actions - ensure order matches _action_split_indexes
        for gripper_ac in all_prev_gripper_actions[device.active_robot]:
            if gripper_ac in action_dict:
                all_prev_gripper_actions[device.active_robot][gripper_ac] = action_dict[gripper_ac]

        env.step(env_action)
        env.render()

        # Also break if we complete the task
        if task_completion_hold_count == 0:
            break

        # state machine to check for having a success for 10 consecutive timesteps
        if env._check_success():  # 成功之后在记录10个时间步的信息
            if task_completion_hold_count > 0:
                task_completion_hold_count -= 1  # latched state, decrement count
            else:
                task_completion_hold_count = 10  # reset count on first success timestep
        else:
            task_completion_hold_count = -1  # null the counter if there's no success

        # limit frame rate if necessary
        if max_fr is not None:
            elapsed = time.time() - start
            diff = 1 / max_fr - elapsed
            if diff > 0:
                time.sleep(diff)

    # ====== episode 结束：写一份 src_BC raw pkl（供 process_pickles.py） ======
    if len(traj_actions) > 0:
        data_dir_raw = os.environ.get("DATA_DIR_RAW", None)
        if data_dir_raw is None:
            raise RuntimeError(
                "环境变量 DATA_DIR_RAW 未设置。请先 export DATA_DIR_RAW=/path/to/data_root，"
                "这样才能让 process_pickles.py 通过 get_raw_paths() 找到你保存的 pkl。"
            )
        # 统一任务名为 lift（小写），方便后续命令行 --task lift
        task_name = "lift"
        demo_outcome = "success" if traj_success else "failure"
        out_dir = Path(data_dir_raw) / "raw" / "osc" / "sim" / task_name / "teleop" / "low" / demo_outcome

        traj = {
            "observations": traj_obs,
            "actions": traj_actions,
            "rewards": traj_rewards,
            "success": int(traj_success),
            "task": task_name,
            # Deterministic / high-fidelity playback helpers
            "sim_state": traj_sim_state,
            "robosuite_env_actions": traj_robosuite_env_actions,
            "norm_delta7": traj_norm_delta7,
        }
        _save_srcbc_raw_pkl(traj, out_dir=out_dir, prefix="lift")

    # cleanup for end of data collection episodes
    env.close()


def gather_demonstrations_as_hdf5(directory, out_dir, env_info):
    """
    Gather demonstrations saved by CustomObsActWrapper (obsact_*.npz) into a single demo.hdf5

    directory: root dir that contains episode folders ep_XXX_XXX
    out_dir: dir where demo.hdf5 will be saved
    env_info: JSON string or dict with env metadata
    """
    hdf5_path = os.path.join(out_dir, "demo.hdf5")
    f = h5py.File(hdf5_path, "w")

    grp = f.create_group("data")

    # Parse env_info for env name (fallback to Unknown)
    try:
        info = json.loads(env_info) if isinstance(env_info, str) else env_info
    except Exception:
        info = {}
    env_name = info.get("env_name", "Unknown")

    num_eps = 0

    for ep_directory in os.listdir(directory):
        ep_dir = os.path.join(directory, ep_directory)
        if not os.path.isdir(ep_dir):
            continue

        npz_files = sorted(glob(os.path.join(ep_dir, "obsact_*.npz")))
        if not npz_files:
            continue

        obs_list, act_list = [], []
        success = False

        for npz_file in npz_files:
            try:
                dic = np.load(npz_file, allow_pickle=True)
                obs = dic["obs"]
                act = dic["act"]
                success = bool(success or dic.get("successful", False))
                # extend lists (obs / act 是数组的序列)
                if len(obs.shape) == 1:
                    obs_list.extend([o for o in obs])
                    act_list.extend([a for a in act])
                else:
                    obs_list.extend([obs[i] for i in range(len(obs))])
                    act_list.extend([act[i] for i in range(len(act))])
            except Exception as e:
                print(f"[WARN] Failed to load {npz_file}: {e}")

        if len(obs_list) == 0 or len(act_list) == 0:
            continue

        num_eps += 1
        ep_grp = grp.create_group(f"demo_{num_eps}")

        # Store model xml if available
        xml_path = os.path.join(ep_dir, "model.xml")
        if os.path.exists(xml_path):
            with open(xml_path, "r") as fh:
                ep_grp.attrs["model_file"] = fh.read()

        # 保证写入浮点数组（维度应一致；你的 wrapper 里 obs 是扁平向量，因此可直接 np.float32）
        ep_grp.create_dataset("obs", data=np.array(obs_list, dtype=np.float32))
        ep_grp.create_dataset("actions", data=np.array(act_list, dtype=np.float32))
        ep_grp.attrs["successful"] = bool(success)

    # metadata attributes
    now = datetime.datetime.now()
    grp.attrs["date"] = f"{now.month}-{now.day}-{now.year}"
    grp.attrs["time"] = f"{now.hour}:{now.minute}:{now.second}"
    grp.attrs["repository_version"] = suite.__version__
    grp.attrs["env"] = str(env_name)  # 防止 None 写入
    grp.attrs["env_info"] = env_info if isinstance(env_info, str) else json.dumps(env_info)

    f.close()


if __name__ == "__main__":
    # Arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory",type=str,default=os.path.join(suite.models.assets_root, "demonstrations_private"),)
    parser.add_argument("--environment", type=str, default="Lift")
    parser.add_argument("--robots",nargs="+",type=str,default="Panda",help="Which robot(s) to use in the env",)
    parser.add_argument("--config",type=str,default="default",help="Specified environment configuration if necessary",)
    parser.add_argument("--arm",type=str,default="right",help="Which arm to control (eg bimanual) 'right' or 'left'",)
    parser.add_argument("--gripper",type=str,default="right", help="Which arm to control (eg bimanual) 'right' or 'left'",)
    parser.add_argument("--camera",nargs="*",type=str,default=["agentview", "robot0_eye_in_hand"],help="camera_names: ('frontview', 'birdview', 'agentview', 'sideview', 'robot0_robotview', 'robot0_eye_in_hand').",)
    parser.add_argument(
        "--controller",
        type=str,
        default="OSC_QUAT",
        help="Choice of controller. Can be generic (e.g. 'OSC_QUAT') or a json file path.",
    )
    parser.add_argument("--device", type=str, default="keyboard")
    parser.add_argument("--pos-sensitivity",type=float,default=1.0,help="How much to scale position user inputs",)
    parser.add_argument("--rot-sensitivity",type=float,default=1.0,help="How much to scale rotation user inputs",)
    parser.add_argument("--renderer",type=str,default="mjviewer", help="Use Mujoco's builtin interactive viewer (mjviewer) or OpenCV viewer (mujoco)",)
    parser.add_argument("--max_fr", default=20,type=int,help="Sleep when simluation runs faster than specified frame rate; 20 fps is real time.",)
    parser.add_argument("--reverse_xy",type=bool,default=False,help="(DualSense Only)Reverse the effect of the x and y axes of the joystick.It is used to handle the case that the left/right and front/back sides of the view are opposite to the LX and LY of the joystick(Push LX up but the robot move left in your view)",)
    args = parser.parse_args()

  
    controller_config = load_composite_controller_config(controller="BASIC")
    for arm_name in ("right", "left"):
        if arm_name in controller_config.get("body_parts", {}):
            controller_config["body_parts"][arm_name]["type"] = args.controller  # "OSC_QUAT"
            controller_config["body_parts"][arm_name]["input_type"] = "delta"
            controller_config["body_parts"][arm_name]["input_ref_frame"] = "world"
            controller_config["body_parts"][arm_name].setdefault("gripper", {"type": "GRIP"})


    # Create argument configuration
    config = {
        "env_name": args.environment,
        "robots": args.robots,
        "controller_configs": controller_config,
    }

    # Check if we're using a multi-armed environment and use env_configuration argument if so
    if "TwoArm" in args.environment:
        config["env_configuration"] = args.config

    # Create environment
    env = suite.make(
        **config,
        has_renderer=True,
        renderer=args.renderer,
        # gripper_types=["PGI40Gripper","PGI40Gripper"],
        gripper_types=["PandaGripper","PandaGripper"],

        has_offscreen_renderer=True,
        render_camera=args.camera[0],
        ignore_done=True,
        reward_shaping=True,
        control_freq=20,
       
        use_camera_obs=True,
        camera_names=args.camera,
        camera_heights=240,
        camera_widths=320,
        camera_depths=False,
      
    )

    # Wrap this with visualization wrapper
    env = VisualizationWrapper(env)

    # Grab reference to controller config and convert it to json-encoded string
    env_info = json.dumps(config)

    # wrap the environment with data collection wrapper
    # tmp_directory = "/home/zz/mujoco_RL_file/robosuite/{}".format(str(time.time()).replace(".", "_"))
    # env = DataCollectionWrapper(env, tmp_directory)
    # custom_sav_dir = Path("/home/zz/mujoco_RL_file/robosuite/custom_human_demos")
    # env = CustomObsActWrapper(env, directory=custom_sav_dir)
    env.reset()
    # print("obs keys:", list(env._observables.keys()))
    # print("obs dim (test):", env._get_current_obs().shape[0])

    # initialize device
    if args.device == "keyboard":
        from robosuite.devices import Keyboard

        device = Keyboard(
            env=env,
            pos_sensitivity=args.pos_sensitivity,
            rot_sensitivity=args.rot_sensitivity,
        )
    elif args.device == "spacemouse":
        from robosuite.devices import SpaceMouse

        device = SpaceMouse(
            env=env,
            pos_sensitivity=args.pos_sensitivity,
            rot_sensitivity=args.rot_sensitivity,
        )

    else:
        raise Exception("Invalid device choice: choose either 'keyboard' or 'spacemouse'.")

    # make a new timestamped directory
    t1, t2 = str(time.time()).split(".")
    new_dir = os.path.join(args.directory, "{}_{}".format(t1, t2))
    os.makedirs(new_dir)

    # ===== 可选：启用远程服务器进行实时状态获取 =====
    # 取消注释以下代码以启用 RoboSuite 服务器进行远程监控
 
    # from robosuite.devices.teleop.robosuite_server import RoboSuiteServer
    # import threading
    
    # # 创建服务器并获取回调
    # get_robot_state = RoboSuiteServer.create_state_callback(env)
    
    # server = RoboSuiteServer(
    #     host_ip="127.0.0.1",  # 修改为你的 IP
    #     port=8092,
    #     env=env,
    #     bimanual_teleop=True,
    #     get_robot_state_callback=get_robot_state,
    # )
    
    # # 在后台线程启动服务器
    # server_thread = threading.Thread(target=server.run, daemon=True)
    # server_thread.start()
    # print("✅ RoboSuite 服务器已在 127.0.0.1:8092 启动")

    
    # collect demonstrations
    while True:
        collect_human_trajectory(env, device, args.arm, args.max_fr)
        # gather_demonstrations_as_hdf5(custom_sav_dir, new_dir, env_info)


# python robosuite/scripts/collect_human_demonstrations.py  --environment TwoArmPegInHole2 --robots DualRM75 --renderer mjviewer 
