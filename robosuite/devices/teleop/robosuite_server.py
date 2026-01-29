import threading
from typing import List, Dict,Optional,Callable
import time
import uvicorn
from fastapi import FastAPI, HTTPException
from loguru import logger
import numpy as np
import scipy.spatial.transform as st

from data_models import MoveGripperRequest, TargetTCPRequest, ActionPrimitiveRequest, BimanualRobotStates

class RoboSuiteServer:
    """
    Bimanual Flexiv Server Class
    """
    # TODO: use UDP to respond
    def __init__(self,
                 host_ip="192.168.2.187",
                 port: int = 8092,
                 env = None,
                 bimanual_teleop: bool = True,
                control_frequency: float = 60.0,  # 控制频率 (Hz)
                 interpolation_rate: float = 0.05,  # TCP 运动插值速率
                 get_robot_state_callback: Optional[Callable] = None,
                 set_tcp_target_callback: Optional[Callable] = None,
                 set_gripper_callback: Optional[Callable] = None,
                 ) -> None:
        """
        初始化 RoboSuite Server
        
        Args:
            host_ip: FastAPI 服务器 IP
            port: FastAPI 服务器端口
            bimanual_teleop: 是否启用双臂遥操作
            env: robosuite environment 对象（可选）
            get_robot_state_callback: 获取机器人状态的回调函数
                signature: (is_left: bool) -> dict with keys:
                    'tcp_pose': [x, y, z, qw, qx, qy, qz]
                    'tcp_vel': [vx, vy, vz, wx, wy, wz]
                    'tcp_wrench': [fx, fy, fz, mx, my, mz]
                    'gripper_state': [width, force]
            set_tcp_target_callback: 设置 TCP 目标的回调函数
                signature: (is_left: bool, target_tcp: List[float]) -> None
            set_gripper_callback: 设置夹爪的回调函数
                signature: (is_left: bool, width: float, velocity: float, force_limit: float) -> None
            control_frequency: 控制循环频率
            interpolation_rate: TCP 运动插值速率（0-1之间，越小越平滑）
        """
        self.host_ip = host_ip
        self.port = port
        self.env = env
        self.bimanual_teleop = bimanual_teleop
        self.control_frequency = control_frequency
        self.interpolation_rate = interpolation_rate
        self.get_robot_state_callback = get_robot_state_callback
        self.set_tcp_target_callback = set_tcp_target_callback
        self.set_gripper_callback = set_gripper_callback
        
        # 当前目标 TCP（用于插值）
        self.left_target_tcp = None
        self.right_target_tcp = None
        self.left_current_tcp = None
        self.right_current_tcp = None
        
        # 夹爪目标状态
        self.left_gripper_target = 0.0
        self.right_gripper_target = 0.0
        
        # 初始化 FastAPI
        self.app = FastAPI()
        self.setup_routes()
        
        # 启动控制循环线程（如果需要实时插值控制）
        self._control_thread_running = False
        self._control_thread = None
        
        logger.info(f"RoboSuite Server initialized (bimanual={bimanual_teleop})")


    def _get_current_robot_state(self, is_left: bool) -> dict:
        """
        获取当前机器人状态（内部方法）
        
        Args:
            is_left: True 表示左臂，False 表示右臂
            
        Returns:
            dict with keys: 'tcp_pose', 'tcp_vel', 'tcp_wrench', 'gripper_state'
        """
        if self.get_robot_state_callback is not None:
            return self.get_robot_state_callback(is_left)
        elif self.env is not None:
            # 直接从 env 获取状态（需要根据 robosuite API 调整）
            return self._get_state_from_env(is_left)
        else:
            # 返回默认状态
            return {
                'tcp_pose': [0.0] * 7,
                'tcp_vel': [0.0] * 6,
                'tcp_wrench': [0.0] * 6,
                'gripper_state': [0.0, 0.0]
            }
    def _get_state_from_env(self, is_left: bool) -> dict:
        """
        从 robosuite env 获取状态
        
        根据环境类型智能获取观测值：
        - 如果 env 有 _get_current_obs_dict，使用该方法（推荐，包含详细信息）
        - 否则使用 _get_current_obs（返回扁平向量）
        - 最后从 sim 数据直接读取
        """
        if self.env is None:
            raise RuntimeError("env is None")
        
        try:
            # 方法 1：优先使用 _get_current_obs_dict（推荐）
            if hasattr(self.env, '_get_current_obs_dict') and callable(self.env._get_current_obs_dict):
                obs_dict = self.env._get_current_obs_dict()
            # 方法 2：直接从 _observables 构建观测字典
            elif hasattr(self.env, '_observables'):
                obs_dict = {}
                obs_cache = {}
                for name, obs_obj in self.env._observables.items():
                    try:
                        val = obs_obj.obs
                        if val is None:
                            val = obs_obj._sensor(obs_cache)
                        if val is not None:
                            obs_dict[name] = np.array(val)
                    except Exception as e:
                        logger.debug(f"无法获取观测 {name}: {e}")
            else:
                # 方法 3：使用 _get_observations，然后尝试解析
                obs = self.env._get_observations() if hasattr(self.env, '_get_observations') else None
                if obs is None:
                    obs = {}
                obs_dict = obs if isinstance(obs, dict) else {}
            
            # 获取机器人索引
            robot_idx = 0 if is_left else 1
            arm_name = 'left' if is_left else 'right'
            
            # ========== TCP 位置和姿态 ==========
            pos = None
            quat_xyzw = None
            quat_wxyz = None
            
            # 优先从观测字典中获取（推荐方式，需要在环境中定义对应观测）
            eef_pos_key = f'{arm_name}_eef_pos'
            eef_quat_key = f'{arm_name}_eef_quat'
            
            if eef_pos_key in obs_dict:
                pos = np.array(obs_dict[eef_pos_key]).flatten().tolist()
                logger.debug(f"从观测字典获取 {arm_name} eef_pos: {pos}")
            
            if eef_quat_key in obs_dict:
                quat_xyzw = np.array(obs_dict[eef_quat_key]).flatten()
                if len(quat_xyzw) >= 4:
                    # robosuite 返回 xyzw 格式
                    quat_wxyz = [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]
                    logger.debug(f"从观测字典获取 {arm_name} eef_quat (wxyz): {quat_wxyz}")
            
            # 如果观测中未定义，从 MuJoCo 直接获取（回退方案）
            if pos is None or quat_wxyz is None:
                if hasattr(self.env, 'robots') and len(self.env.robots) > robot_idx:
                    robot = self.env.robots[robot_idx]
                    
                    # 获取末端执行器位置
                    if hasattr(robot, 'eef_site') and self.env.sim is not None:
                        try:
                            if pos is None:
                                pos = self.env.sim.data.get_site_xpos(robot.eef_site).tolist()
                                logger.debug(f"从 MuJoCo 获取 {arm_name} eef_pos: {pos}")
                            
                            if quat_wxyz is None:
                                # 获取末端执行器方向矩阵，转换为四元数
                                eef_mat = self.env.sim.data.get_site_xmat(robot.eef_site)
                                eef_mat = eef_mat.reshape((3, 3))
                                import scipy.spatial.transform as st
                                quat_xyzw = st.Rotation.from_matrix(eef_mat).as_quat()
                                quat_wxyz = [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]
                                logger.debug(f"从 MuJoCo 获取 {arm_name} eef_quat (wxyz): {quat_wxyz}")
                        except Exception as e:
                            logger.warning(f"从 MuJoCo 获取 {arm_name} 状态失败: {e}")
            
            if pos is None:
                pos = [0.0, 0.0, 0.0]
            if quat_wxyz is None:
                quat_wxyz = [1.0, 0.0, 0.0, 0.0]
            
            tcp_pose = list(pos) + list(quat_wxyz)
            
            # ========== TCP 速度 ==========
            tcp_vel = [0.0] * 6
            eef_vel_key = f'{arm_name}_eef_vel'
            if eef_vel_key in obs_dict:
                vel_val = np.array(obs_dict[eef_vel_key]).flatten()
                tcp_vel = vel_val.tolist()[:6]
            
            # ========== TCP 力/力矩（Wrench） ==========
            wrench = [0.0] * 6
            wrench_key = f'wrench{robot_idx}'
            if wrench_key in obs_dict:
                wrench_val = np.array(obs_dict[wrench_key]).flatten()
                wrench = wrench_val.tolist()[:6]
            
            # ========== 夹爪状态 ==========
            gripper_state = [0.0, 0.0]  # [width, force]
            gripper_key = f'gripper{robot_idx}_state'
            
            if gripper_key in obs_dict:
                gripper_val = obs_dict[gripper_key]
                if isinstance(gripper_val, (list, np.ndarray)):
                    gripper_val = np.array(gripper_val).flatten()
                    if len(gripper_val) > 0:
                        gripper_state[0] = float(gripper_val[0])
                    if len(gripper_val) > 1:
                        gripper_state[1] = float(gripper_val[1])
                else:
                    gripper_state[0] = float(gripper_val)
            
            logger.debug(
                f"Got robot state for {'left' if is_left else 'right'}: "
                f"pos={pos}, quat={quat_wxyz}, gripper={gripper_state}"
            )
            
            return {
                'tcp_pose': tcp_pose,
                'tcp_vel': tcp_vel,
                'tcp_wrench': wrench,
                'gripper_state': gripper_state
            }
            
        except Exception as e:
            logger.error(f"Error getting state from env for {'left' if is_left else 'right'}: {e}")
            import traceback
            traceback.print_exc()
            # 返回默认状态
            return {
                'tcp_pose': [0.0] * 7,
                'tcp_vel': [0.0] * 6,
                'tcp_wrench': [0.0] * 6,
                'gripper_state': [0.0, 0.0]
            }
    
    def _set_tcp_target(self, is_left: bool, target_tcp: List[float]):
        """
        设置 TCP 目标位置（内部方法）
        """
        if self.set_tcp_target_callback is not None:
            self.set_tcp_target_callback(is_left, target_tcp)
        elif self.env is not None:
            self._set_tcp_in_env(is_left, target_tcp)
        else:
            raise RuntimeError("Either env or set_tcp_target_callback must be provided")
    
    def _set_tcp_in_env(self, is_left: bool, target_tcp: List[float]):
        """
        在 robosuite env 中设置 TCP（需要根据实际 API 调整）
        
        TODO: 根据你的 robosuite 环境调整此方法
        """
        if self.env is None:
            raise RuntimeError("env is None")
        
        # 存储目标位置用于插值
        if is_left:
            self.left_target_tcp = np.array(target_tcp)
        else:
            self.right_target_tcp = np.array(target_tcp)
        
        # TODO: 根据你的 robosuite 环境实现实际的 TCP 控制
        # 可能需要：
        # 1. 直接设置目标位置（如果支持）
        # 2. 或者通过动作空间设置（需要逆运动学）
        # 示例：
        # action = self._tcp_to_action(target_tcp, is_left)
        # self.env.step(action)
    
    def _set_gripper_target(self, is_left: bool, width: float, velocity: float, force_limit: float):
        """
        设置夹爪目标（内部方法）
        """
        if self.set_gripper_callback is not None:
            self.set_gripper_callback(is_left, width, velocity, force_limit)
        elif self.env is not None:
            self._set_gripper_in_env(is_left, width, velocity, force_limit)
        else:
            raise RuntimeError("Either env or set_gripper_callback must be provided")
    
    def _set_gripper_in_env(self, is_left: bool, width: float, velocity: float, force_limit: float):
        """
        在 robosuite env 中设置夹爪（需要根据实际 API 调整）
        """
        if self.env is None:
            raise RuntimeError("env is None")
        
        # 存储目标宽度
        if is_left:
            self.left_gripper_target = width
        else:
            self.right_gripper_target = width
        
        # TODO: 根据你的 robosuite 环境实现实际的夹爪控制
        # robosuite 通常通过动作空间的最后几个维度控制夹爪
    
    @staticmethod
    def create_state_callback(env):
        """
        创建一个状态获取回调函数，用于从 robosuite 环境获取机器人状态
        
        Args:
            env: robosuite 环境对象
            
        Returns:
            callable: 状态获取回调函数
        """
        def get_robot_state(is_left: bool) -> dict:
            """从 robosuite env 获取状态"""
            try:
                # 获取观测字典
                if hasattr(env, '_get_current_obs_dict') and callable(env._get_current_obs_dict):
                    obs_dict = env._get_current_obs_dict()
                else:
                    obs_dict = {}
                
                robot_idx = 0 if is_left else 1
                arm_name = 'left' if is_left else 'right'
                
                # TCP 位置
                eef_pos_key = f'{arm_name}_eef_pos'
                if eef_pos_key in obs_dict:
                    pos = np.array(obs_dict[eef_pos_key]).flatten().tolist()
                else:
                    pos = [0.0, 0.0, 0.0]
                
                # TCP 四元数
                eef_quat_key = f'{arm_name}_eef_quat'
                if eef_quat_key in obs_dict:
                    quat_val = np.array(obs_dict[eef_quat_key]).flatten()
                    if len(quat_val) >= 4:
                        quat_wxyz = [quat_val[3], quat_val[0], quat_val[1], quat_val[2]]
                    else:
                        quat_wxyz = [1.0, 0.0, 0.0, 0.0]
                else:
                    quat_wxyz = [1.0, 0.0, 0.0, 0.0]
                
                tcp_pose = pos + quat_wxyz
                
                # TCP 速度
                eef_vel_key = f'{arm_name}_eef_vel'
                tcp_vel = obs_dict.get(eef_vel_key, [0.0]*6)
                if isinstance(tcp_vel, np.ndarray):
                    tcp_vel = tcp_vel.tolist()[:6]
                else:
                    tcp_vel = list(tcp_vel)[:6]
                
                # TCP 力/力矩
                wrench_key = f'wrench{robot_idx}'
                tcp_wrench = obs_dict.get(wrench_key, [0.0]*6)
                if isinstance(tcp_wrench, np.ndarray):
                    tcp_wrench = tcp_wrench.tolist()[:6]
                else:
                    tcp_wrench = list(tcp_wrench)[:6]
                
                # 夹爪状态
                gripper_key = f'gripper{robot_idx}_state'
                gripper_state = [0.0, 0.0]
                if gripper_key in obs_dict:
                    gripper_val = obs_dict[gripper_key]
                    if isinstance(gripper_val, np.ndarray):
                        gripper_val = gripper_val.flatten()
                    if len(gripper_val) > 0:
                        gripper_state[0] = float(gripper_val[0])
                    if len(gripper_val) > 1:
                        gripper_state[1] = float(gripper_val[1])
                
                return {
                    'tcp_pose': tcp_pose,
                    'tcp_vel': tcp_vel,
                    'tcp_wrench': tcp_wrench,
                    'gripper_state': gripper_state
                }
            except Exception as e:
                logger.warning(f"Error in get_robot_state callback: {e}")
                return {
                    'tcp_pose': [0.0] * 7,
                    'tcp_vel': [0.0] * 6,
                    'tcp_wrench': [0.0] * 6,
                    'gripper_state': [0.0, 0.0]
                }
        
        return get_robot_state

    def setup_routes(self):
        """设置 FastAPI 路由"""
        
        @self.app.post('/clear_fault')
        async def clear_fault() -> List[str]:
            """清除故障（仿真中通常不需要，但保持接口兼容性）"""
            logger.info("Clear fault called (simulation mode - no action needed)")
            return ["No fault in simulation"]
        
        @self.app.get('/get_current_robot_states')
        async def get_current_robot_states() -> BimanualRobotStates:
            """获取当前机器人状态"""
            try:
                # 获取左臂状态
                left_state = self._get_current_robot_state(is_left=True)
                
                # 获取右臂状态（如果启用双臂）
                if self.bimanual_teleop:
                    right_state = self._get_current_robot_state(is_left=False)
                else:
                    right_state = {
                        'tcp_pose': [0.0] * 7,
                        'tcp_vel': [0.0] * 6,
                        'tcp_wrench': [0.0] * 6,
                        'gripper_state': [0.0] * 2
                    }
                
                return BimanualRobotStates(
                    leftRobotTCP=left_state['tcp_pose'],
                    rightRobotTCP=right_state['tcp_pose'],
                    leftRobotTCPVel=left_state['tcp_vel'],
                    rightRobotTCPVel=right_state['tcp_vel'],
                    leftRobotTCPWrench=left_state['tcp_wrench'],
                    rightRobotTCPWrench=right_state['tcp_wrench'],
                    leftGripperState=left_state['gripper_state'],
                    rightGripperState=right_state['gripper_state']
                )
            except Exception as e:
                logger.error(f"Error getting robot states: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post('/move_gripper/{robot_side}')
        async def move_gripper(robot_side: str, request: MoveGripperRequest) -> Dict[str, str]:
            """移动夹爪"""
            if robot_side not in ['left', 'right']:
                raise HTTPException(status_code=400, detail="Invalid robot side. Use 'left' or 'right'.")
            if not self.bimanual_teleop and robot_side == 'right':
                raise HTTPException(status_code=400, detail="Right robot not available in single-arm mode.")
            
            try:
                is_left = (robot_side == 'left')
                self._set_gripper_target(is_left, request.width, request.velocity, request.force_limit)
                return {
                    "message": f"{robot_side.capitalize()} gripper moving to width {request.width} "
                               f"with velocity {request.velocity} and force limit {request.force_limit}"
                }
            except Exception as e:
                logger.error(f"Error moving gripper: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post('/move_gripper_force/{robot_side}')
        async def move_gripper_force(robot_side: str, request: MoveGripperRequest) -> Dict[str, str]:
            """力控夹爪"""
            if robot_side not in ['left', 'right']:
                raise HTTPException(status_code=400, detail="Invalid robot side. Use 'left' or 'right'.")
            if not self.bimanual_teleop and robot_side == 'right':
                raise HTTPException(status_code=400, detail="Right robot not available in single-arm mode.")
            
            try:
                # 仿真中，力控可以简化为使用较小的宽度
                is_left = (robot_side == 'left')
                # 使用较小的宽度来模拟力控
                target_width = min(request.width, 0.01)  # 限制最小宽度
                self._set_gripper_target(is_left, target_width, request.velocity, request.force_limit)
                return {
                    "message": f"{robot_side.capitalize()} gripper grasp with force limit {request.force_limit}"
                }
            except Exception as e:
                logger.error(f"Error in force gripper control: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post('/stop_gripper/{robot_side}')
        async def stop_gripper(robot_side: str) -> Dict[str, str]:
            """停止夹爪"""
            if robot_side not in ['left', 'right']:
                raise HTTPException(status_code=400, detail="Invalid robot side. Use 'left' or 'right'.")
            if not self.bimanual_teleop and robot_side == 'right':
                raise HTTPException(status_code=400, detail="Right robot not available in single-arm mode.")
            
            logger.info(f"{robot_side.capitalize()} gripper stopped")
            return {"message": f"{robot_side.capitalize()} gripper stopping"}
        
        @self.app.post('/move_tcp/{robot_side}')
        async def move_tcp(robot_side: str, request: TargetTCPRequest) -> Dict[str, str]:
            """移动 TCP 到目标位置"""
            if robot_side not in ['left', 'right']:
                raise HTTPException(status_code=400, detail="Invalid robot side. Use 'left' or 'right'.")
            if not self.bimanual_teleop and robot_side == 'right':
                raise HTTPException(status_code=400, detail="Right robot not available in single-arm mode.")
            
            try:
                is_left = (robot_side == 'left')
                self._set_tcp_target(is_left, request.target_tcp)
                return {
                    "message": f"{robot_side.capitalize()} robot moving to target tcp {request.target_tcp}"
                }
            except Exception as e:
                logger.error(f"Error moving TCP: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post('/execute_primitive/{robot_side}')
        async def execute_primitive(robot_side: str, request: ActionPrimitiveRequest) -> Dict[str, str]:
            """执行动作基元（仿真中可能不需要，但保持接口兼容性）"""
            if robot_side not in ['left', 'right']:
                raise HTTPException(status_code=400, detail="Invalid robot side. Use 'left' or 'right'.")
            if not self.bimanual_teleop and robot_side == 'right':
                raise HTTPException(status_code=400, detail="Right robot not available in single-arm mode.")
            
            logger.warning(f"Primitive execution not implemented in simulation: {request.primitive_cmd}")
            return {"message": f"{robot_side.capitalize()} robot primitive execution not supported in simulation"}
        
        @self.app.get('/get_current_tcp/{robot_side}')
        async def get_current_tcp(robot_side: str) -> List[float]:
            """获取当前 TCP 位置"""
            if robot_side not in ['left', 'right']:
                raise HTTPException(status_code=400, detail="Invalid robot side. Use 'left' or 'right'.")
            if not self.bimanual_teleop and robot_side == 'right':
                raise HTTPException(status_code=400, detail="Right robot not available in single-arm mode.")
            
            try:
                is_left = (robot_side == 'left')
                state = self._get_current_robot_state(is_left)
                return state['tcp_pose']
            except Exception as e:
                logger.error(f"Error getting TCP: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post('/birobot_go_home')
        async def birobot_go_home() -> Dict[str, str]:
            """回到初始位置"""
            logger.info("Go home called (simulation mode)")
            # TODO: 实现回到初始位置的逻辑
            return {"message": "Go home not implemented in simulation"}
    
    def run(self):
        """运行 FastAPI 服务器"""
        logger.info(f"Start RoboSuite Robot Fast-API Server at {self.host_ip}:{self.port}")
        uvicorn.run(self.app, host=self.host_ip, port=self.port, log_level="critical")
def main():
    """测试函数"""
    from hydra import initialize, compose
    
    with initialize(config_path='../../../config', version_base="1.3"):
        cfg = compose(config_name="real_world_env")
    
    # 创建服务器（需要传入 env 或回调函数）
    server = RoboSuiteServer(
        host_ip=cfg.task.robot_server.host_ip,
        port=cfg.task.robot_server.port,
        bimanual_teleop=cfg.task.robot_server.bimanual_teleop
    )
    server.run()


if __name__ == "__main__":
    main()