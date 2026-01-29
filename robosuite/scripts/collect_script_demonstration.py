import os
import numpy as np
import pickle
import robosuite as suite
from robosuite.wrappers import GymWrapper
from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers import DataCollectionWrapper, VisualizationWrapper,CustomObsActWrapper
from pathlib import Path

def randomize_objects(env):
    """
    随机初始化 peg 和 hole 的位姿，模拟不同插拔起始条件。
    """
    peg_pos = np.array([0.0, -0.13, 1.0]) + np.random.uniform(-0.02, 0.02, 3)
    hole_pos = np.array([0.0, 0.13, 1.0]) + np.random.uniform(-0.02, 0.02, 3)
    peg_quat = [0, 0, 0.707, 0.707]
    hole_quat = [0, 0, 0.707, 0.707]

    env.sim.model.body_pos[env.peg_body_id] = peg_pos
    env.sim.model.body_pos[env.hole_body_id] = hole_pos
    env.sim.model.body_quat[env.peg_body_id] = peg_quat
    env.sim.model.body_quat[env.hole_body_id] = hole_quat
    env.sim.forward()

def scripted_policy(env, step):
    """
    脚本化动作生成器。
    每步输出 20 维动作向量：两臂 [Δx, Δy, Δz, Δquat(4), M, D, K]
    """
    # 默认静止动作
    act = np.zeros(env.action_dim)
    print(env.action_dim)

    peg_pos = env.sim.data.get_body_xpos(env.peg.root_body)
    hole_pos = env.sim.data.get_body_xpos(env.hole.root_body)

    right_ee_id = env.robots[0].eef_site_id["right"]
    left_ee_id  = env.robots[1].eef_site_id["right"]

    right_ee_pos = env.sim.data.site_xpos[right_ee_id]
    left_ee_pos  = env.sim.data.site_xpos[left_ee_id]
     # === 阶段定义 ===
    if step < 50:
        # 阶段1: 对齐 peg/hole 上方并下降
        right_target = peg_pos + np.array([0, 0, 0.05])
        left_target  = hole_pos + np.array([0, 0, 0.05])
        delta_r = 0.5 * (right_target - right_ee_pos)
        delta_l = 0.5 * (left_target - left_ee_pos)
        act[0:3] = delta_r
        act[10:13] = delta_l

    elif step < 80:
        # 阶段2: 闭合夹爪
        env.robots[0].grip_action(-1.0)  # 右臂夹取 peg
        env.robots[1].grip_action(-1.0)  # 左臂夹取 hole

    elif step < 120:
        # 阶段3: 抬起
        right_target = peg_pos + np.array([0, 0, 0.20])
        left_target  = hole_pos + np.array([0, 0, 0.20])
        delta_r = 0.5 * (right_target - right_ee_pos)
        delta_l = 0.5 * (left_target - left_ee_pos)
        act[0:3] = delta_r
        act[10:13] = delta_l

    elif step < 180:
        # 阶段4: 移动 peg 向 hole 插入方向靠近
        pre_insert_target = hole_pos + np.array([0, 0, 0.15])
        delta_r = 0.3 * (pre_insert_target - right_ee_pos)
        act[0:3] = delta_r

    elif step < 220:
        # 阶段5: 插入
        insert_target = hole_pos + np.array([0, 0, 0.0])
        delta_r = 0.2 * (insert_target - right_ee_pos)
        act[0:3] = delta_r

    else:
        # 阶段6: 保持稳定（发零动作）
        act[:] = 0.0

    # === 加上默认阻抗参数 ===
    # (M, D, K 可设常值)
    act[7:10] = [1.0, 30.0, 500.0]
    act[17:20] = [1.0, 30.0, 500.0]

    return np.clip(act, -1.0, 1.0)

def collect_trajectory(env, episode_id, save_dir="./scripted_data"):
    os.makedirs(save_dir, exist_ok=True)
    obs = env.reset()
    randomize_objects(env)

    traj = {"obs": [], "action": [], "reward": [], "done": []}

    for t in range(250):
        action = scripted_policy(env, t)



        obs, reward, done, _ = env.step(action)
        env.render()
        traj["obs"].append(obs)
        traj["action"].append(action)
        traj["reward"].append(reward)
        traj["done"].append(done)

        if done or t == 249:
            print(f"Episode {episode_id} finished at step {t}")
            break

    # 保存轨迹
    with open(os.path.join(save_dir, f"traj_{episode_id:03d}.pkl"), "wb") as f:
        pickle.dump(traj, f)

def main():
    controller_config = load_composite_controller_config(controller="BASIC")

    env = suite.make(
        env_name="TwoArmPegInHole2",
        robots=["RM75", "RM75"],
        env_configuration="parallel",
        gripper_types=["Robotiq85Gripper", "Robotiq85Gripper"],
        has_renderer=True,
        renderer = "mjviewer",
        has_offscreen_renderer=False,
        controller_configs=controller_config,
        use_camera_obs=False,
        reward_shaping=True,
        control_freq=20,
    )

    print("wrapper:",env.action_dim)
    env = VisualizationWrapper(env)
    custom_sav_dir = Path("/home/zz/mujoco_RL_file/robosuite/custom_script_demos")
    env = CustomObsActWrapper(env, directory=custom_sav_dir)
    # env = GymWrapper(env)
    print("wrapper:",env.robots.controller.control_dim)
    # 收集 50 条脚本化轨迹
    for i in range(50):
        collect_trajectory(env, i)

    print("✅ 数据收集完成，共保存 50 条轨迹。")

if __name__ == "__main__":
    main()
