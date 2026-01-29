"""
This demo script demonstrates the various functionalities of each controller available within robosuite.

For a given controller, runs through each dimension and executes a perturbation "test_value" from its
neutral (stationary) value for a certain amount of time "steps_per_action", and then returns to all neutral values
for time "steps_per_rest" before proceeding with the next action dim.

    E.g.: Given that the expected action space of the Pos / Ori (OSC_POSE) controller (without a gripper) is
    (dx, dy, dz, droll, dpitch, dyaw), the testing sequence of actions over time will be:

        ***START OF DEMO***
        ( dx,  0,  0,  0,  0,  0, grip)     <-- Translation in x-direction      for 'steps_per_action' steps
        (  0,  0,  0,  0,  0,  0, grip)     <-- No movement (pause)             for 'steps_per_rest' steps
        (  0, dy,  0,  0,  0,  0, grip)     <-- Translation in y-direction      for 'steps_per_action' steps
        (  0,  0,  0,  0,  0,  0, grip)     <-- No movement (pause)             for 'steps_per_rest' steps
        (  0,  0, dz,  0,  0,  0, grip)     <-- Translation in z-direction      for 'steps_per_action' steps
        (  0,  0,  0,  0,  0,  0, grip)     <-- No movement (pause)             for 'steps_per_rest' steps
        (  0,  0,  0, dr,  0,  0, grip)     <-- Rotation in roll (x) axis       for 'steps_per_action' steps
        (  0,  0,  0,  0,  0,  0, grip)     <-- No movement (pause)             for 'steps_per_rest' steps
        (  0,  0,  0,  0, dp,  0, grip)     <-- Rotation in pitch (y) axis      for 'steps_per_action' steps
        (  0,  0,  0,  0,  0,  0, grip)     <-- No movement (pause)             for 'steps_per_rest' steps
        (  0,  0,  0,  0,  0, dy, grip)     <-- Rotation in yaw (z) axis        for 'steps_per_action' steps
        (  0,  0,  0,  0,  0,  0, grip)     <-- No movement (pause)             for 'steps_per_rest' steps
        ***END OF DEMO***

    Thus the OSC_POSE controller should be expected to sequentially move linearly in the x direction first,
        then the y direction, then the z direction, and then begin sequentially rotating about its x-axis,
        then y-axis, then z-axis.

Please reference the documentation of Controllers in the Modules section for an overview of each controller.
Controllers are expected to behave in a generally controlled manner, according to their control space. The expected
sequential qualitative behavior during the test is described below for each controller:

* OSC_POSE: Gripper moves sequentially and linearly in x, y, z direction, then sequentially rotates in x-axis, y-axis,
            z-axis, relative to the global coordinate frame
* OSC_POSITION: Gripper moves sequentially and linearly in x, y, z direction, relative to the global coordinate frame
* IK_POSE: Gripper moves sequentially and linearly in x, y, z direction, then sequentially rotates in x-axis, y-axis,
            z-axis, relative to the local robot end effector frame
* JOINT_POSITION: Robot Joints move sequentially in a controlled fashion
* JOINT_VELOCITY: Robot Joints move sequentially in a controlled fashion
* JOINT_TORQUE: Unlike other controllers, joint torque controller is expected to act rather lethargic, as the
            "controller" is really just a wrapper for direct torque control of the mujoco actuators. Therefore, a
            "neutral" value of 0 torque will not guarantee a stable robot when it has non-zero velocity!

"""

"""
This demo script demonstrates the various functionalities of each controller available within robosuite.
(原始说明保持不变)
"""
import time
from typing import Dict

import numpy as np
import robosuite as suite
from robosuite.controllers.composite.composite_controller_factory import refactor_composite_controller_config
from robosuite.utils.input_utils import *

MAX_FR = 25  # max frame rate for running simluation

if __name__ == "__main__":

    # Create dict to hold options that will be passed to env creation call
    options = {}

    # print welcome info
    print("Welcome to robosuite v{}!".format(suite.__version__))
    print(suite.__logo__)

    # Choose environment and add it to options
    options["env_name"] = choose_environment()

    # If a multi-arm environment has been chosen, choose configuration and appropriate robot(s)
    if "TwoArm" in options["env_name"]:
        # Choose env config and add it to options
        options["env_configuration"] = choose_multi_arm_config()

        # If chosen configuration was bimanual, the corresponding robot must be Baxter. Else, have user choose robots
        if options["env_configuration"] == "bimanual":
            options["robots"] = "Baxter"
        else:
            options["robots"] = []

            # Have user choose two robots
            print("A multiple single-arm configuration was chosen.\n")

            for i in range(2):
                print("Please choose Robot {}...\n".format(i))
                options["robots"].append(choose_robots(exclude_bimanual=True))
    # If a humanoid environment has been chosen, choose humanoid robots
    elif "Humanoid" in options["env_name"]:
        options["robots"] = choose_robots(use_humanoids=True)
    # Else, we simply choose a single (single-armed) robot to instantiate in the environment
    else:
        options["robots"] = choose_robots(exclude_bimanual=True)

    # Hacky way to grab joint dimension for now
    joint_dim = 6 if options["robots"] == "UR5e" else (16 if options["robots"] == "GR1" else 7)

    # Choose controller
    controller_name = choose_controller(part_controllers=True)

    # Load the desired controller
    arm_controller_config = suite.load_part_controller_config(default_controller=controller_name)
    robot = options["robots"][0] if isinstance(options["robots"], list) else options["robots"]
    options["controller_configs"] = refactor_composite_controller_config(
        arm_controller_config, robot, ["right", "left"]
    )

    # Define the pre-defined controller actions to use (action_dim, num_test_steps, test_value)
    controller_settings = {
        "OSC_POSE": [6, 6, 0.1],
        "OSC_POSITION": [3, 3, 0.1],
        "IK_POSE": [6, 6, 0.01],
        "JOINT_POSITION": [joint_dim, joint_dim, 0.2],
        "JOINT_VELOCITY": [joint_dim, joint_dim, -0.1],
        "JOINT_TORQUE": [joint_dim, joint_dim, 0.25],
    }

    # Define variables for each controller test
    action_dim = controller_settings[controller_name][0]
    num_test_steps = controller_settings[controller_name][1]
    test_value = controller_settings[controller_name][2]

    # Define the number of timesteps to use per controller action as well as timesteps in between actions
    steps_per_action = 75
    steps_per_rest = 75

    # initialize the task
    env = suite.make(
        **options,
        has_renderer=True,
        has_offscreen_renderer=False,
        ignore_done=True,
        use_camera_obs=False,
        horizon=(steps_per_action + steps_per_rest) * num_test_steps,
        control_freq=20,
        gripper_types=["Robotiq85Gripper","Robotiq85Gripper"],
    )
    env.reset()
    # 默认摄像机 id，-1 让环境选择
    try:
        env.viewer.set_camera(camera_id=-1)
    except Exception:
        pass

    # 为每个 robot 确定 gripper dim 与期望 robot.action_dim（用于按 robot 切分 total_action）
    per_robot_info = []
    for robot in env.robots:
        # 取右臂 gripper dim（如果无右侧则尝试其他）
        try:
            r_gripper_dim = robot.gripper["right"].dof
        except Exception:
            # 备选取第一个 gripper
            r_gripper_dim = next(iter(robot.gripper.values())).dof if robot.gripper else 0
        per_robot_info.append({"robot_action_dim": robot.action_dim, "gripper_dim": r_gripper_dim})

    print("per_robot_info:", per_robot_info)
    neutral_block = np.zeros(action_dim)

    # 主测试循环：对每个 test dim 执行动作段与休息段
    for count in range(num_test_steps):
        # 构造当前要测试的 action（长度 = action_dim）
        action = neutral_block.copy()
        if controller_name in {"IK_POSE", "OSC_POSE"} and count > 2:
            vec = np.zeros(3)
            vec[count - 3] = test_value
            action[3:6] = vec
        else:
            if count < action_dim:
                action[count] = test_value

        # 构建 total_action，按每个 robot 精确填充至其 robot.action_dim（使用 block 重复并裁剪）
        robot_parts = []
        for info in per_robot_info:
            robot_len = info["robot_action_dim"]
            grip_dim = info["gripper_dim"]
            block = np.concatenate([action, np.zeros(grip_dim, dtype=np.float32)])
            if robot_len == 0:
                robot_part = np.array([], dtype=np.float32)
            else:
                repeats = int(np.ceil(robot_len / block.size))
                robot_part = np.tile(block, repeats)[:robot_len]
            robot_parts.append(robot_part)
        total_action = np.concatenate(robot_parts) if len(robot_parts) > 0 else np.array([], dtype=np.float32)

        # sanity check: trim or pad to env.action_dim if necessary
        expected_len = env.action_dim
        if total_action.size > expected_len:
            total_action = total_action[:expected_len]
        elif total_action.size < expected_len:
            pad = np.zeros(expected_len - total_action.size, dtype=np.float32)
            total_action = np.concatenate([total_action, pad])

        print("Stepping with total_action length:", total_action.size, "expected:", expected_len)
        # 执行动作若干步（steps_per_action）
        for _ in range(steps_per_action):
            start = time.time()
            env.step(total_action)
            env.render()
            elapsed = time.time() - start
            diff = 1 / MAX_FR - elapsed
            if diff > 0:
                time.sleep(diff)

        # 休息段：发送 neutral（全零）动作
        neutral_total_parts = []
        for info in per_robot_info:
            robot_len = info["robot_action_dim"]
            grip_dim = info["gripper_dim"]
            block = np.concatenate([np.zeros(action_dim, dtype=np.float32), np.zeros(grip_dim, dtype=np.float32)])
            if robot_len == 0:
                robot_part = np.array([], dtype=np.float32)
            else:
                repeats = int(np.ceil(robot_len / block.size))
                robot_part = np.tile(block, repeats)[:robot_len]
            neutral_total_parts.append(robot_part)
        neutral_total_action = np.concatenate(neutral_total_parts) if len(neutral_total_parts) > 0 else np.array([], dtype=np.float32)

        if neutral_total_action.size > expected_len:
            neutral_total_action = neutral_total_action[:expected_len]
        elif neutral_total_action.size < expected_len:
            pad = np.zeros(expected_len - neutral_total_action.size, dtype=np.float32)
            neutral_total_action = np.concatenate([neutral_total_action, pad])

        for _ in range(steps_per_rest):
            start = time.time()
            env.step(neutral_total_action)
            env.render()
            elapsed = time.time() - start
            diff = 1 / MAX_FR - elapsed
            if diff > 0:
                time.sleep(diff)

    # Shut down this env before starting the next test
    env.close()