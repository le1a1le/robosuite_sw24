"""
RoboSuite 服务器集成示例
=======================

此示例展示如何在 robosuite 环境中集成 RoboSuite 服务器以获取机器人状态和进行遥操作。

使用方法：
    python robosuite_server_integration_example.py
"""

import robosuite as suite
from robosuite.devices.teleop.robosuite_server import RoboSuiteServer
from robosuite.wrappers import VisualizationWrapper
import threading
import time
import numpy as np


def main():
    """主函数：创建环境、服务器，并展示状态获取"""
    
    print("=" * 80)
    print("🤖 RoboSuite 服务器集成示例")
    print("=" * 80)
    
    # 1. 创建 robosuite 环境
    print("\n1️⃣  创建 robosuite 环境...")
    env = suite.make(
        env_name="TwoArmPegInHole2",
        robots="DualRM75",
        has_renderer=False,
        has_offscreen_renderer=True,
        control_freq=20,
        use_camera_obs=False,
    )
    env.reset()
    print("✅ 环境创建成功！")
    
    # 2. 创建状态获取回调
    print("\n2️⃣  创建状态获取回调...")
    get_robot_state = RoboSuiteServer.create_state_callback(env)
    print("✅ 回调创建成功！")
    
    # 3. 创建并启动服务器
    print("\n3️⃣  创建 RoboSuite 服务器...")
    server = RoboSuiteServer(
        host_ip="127.0.0.1",
        port=8092,
        env=env,
        bimanual_teleop=True,
        get_robot_state_callback=get_robot_state,
    )
    print("✅ 服务器创建成功！")
    
    # 在后台线程启动服务器
    print("\n4️⃣  在后台启动服务器线程...")
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()
    print("✅ 服务器线程启动成功！")
    print("📡 服务器运行在 http://127.0.0.1:8092")
    
    # 5. 测试状态获取
    print("\n5️⃣  测试状态获取...")
    print("-" * 80)
    
    try:
        # 调用回调函数获取状态（模拟 API 调用）
        print("\n【左臂状态】")
        left_state = get_robot_state(is_left=True)
        print(f"  TCP 位置: {np.round(left_state['tcp_pose'][:3], 4)}")
        print(f"  TCP 四元数: {np.round(left_state['tcp_pose'][3:], 4)}")
        print(f"  TCP 速度: {np.round(left_state['tcp_vel'], 4)}")
        print(f"  Wrench: {np.round(left_state['tcp_wrench'], 4)}")
        print(f"  夹爪状态: {left_state['gripper_state']}")
        
        print("\n【右臂状态】")
        right_state = get_robot_state(is_left=False)
        print(f"  TCP 位置: {np.round(right_state['tcp_pose'][:3], 4)}")
        print(f"  TCP 四元数: {np.round(right_state['tcp_pose'][3:], 4)}")
        print(f"  TCP 速度: {np.round(right_state['tcp_vel'], 4)}")
        print(f"  Wrench: {np.round(right_state['tcp_wrench'], 4)}")
        print(f"  夹爪状态: {right_state['gripper_state']}")
        
        print("\n✅ 状态获取成功！")
        
    except Exception as e:
        print(f"❌ 状态获取失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 6. 运行环境步骤并持续获取状态
    print("\n6️⃣  运行环境并持续获取状态...")
    print("-" * 80)
    
    try:
        for step in range(5):
            # 随机动作
            action = env.action_space.sample()
            obs, reward, done, info = env.step(action)
            
            # 获取当前状态
            left_state = get_robot_state(is_left=True)
            right_state = get_robot_state(is_left=False)
            
            print(f"\n[Step {step + 1}]")
            print(f"  Left TCP:  {np.round(left_state['tcp_pose'][:3], 4)}")
            print(f"  Right TCP: {np.round(right_state['tcp_pose'][:3], 4)}")
            print(f"  Left Gripper:  {left_state['gripper_state']}")
            print(f"  Right Gripper: {right_state['gripper_state']}")
            
            if done:
                break
        
        print("\n✅ 环境运行成功！")
        
    except Exception as e:
        print(f"❌ 环境运行失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 7. 服务器信息
    print("\n" + "=" * 80)
    print("📚 服务器 API 端点")
    print("=" * 80)
    print("""
    GET  /get_current_robot_states
        获取双臂机器人的完整状态（TCP位置、速度、力矩、夹爪状态）
    
    GET  /get_current_tcp/{robot_side}
        获取指定臂的 TCP 位置（左 or 右）
    
    POST /move_tcp/{robot_side}
        移动指定臂到目标 TCP 位置
        请求体: {"target_tcp": [x, y, z, qw, qx, qy, qz]}
    
    POST /move_gripper/{robot_side}
        控制指定臂的夹爪
        请求体: {"width": 0.1, "velocity": 10.0, "force_limit": 5.0}
    
    POST /move_gripper_force/{robot_side}
        以力控方式控制夹爪
        请求体: {"width": 0.1, "velocity": 10.0, "force_limit": 5.0}
    
    POST /stop_gripper/{robot_side}
        停止指定臂的夹爪
    """)
    
    print("\n💡 提示：")
    print("  - 服务器运行在后台线程，不会阻塞主程序")
    print("  - 可以使用 curl 或 Postman 测试 API")
    print("  - 例如: curl http://127.0.0.1:8092/get_current_robot_states")
    
    # 保持程序运行
    print("\n⏳ 服务器继续运行... 按 Ctrl+C 退出")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n👋 程序退出")
        env.close()


if __name__ == "__main__":
    main()

