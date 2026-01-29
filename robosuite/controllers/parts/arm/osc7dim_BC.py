import numpy as np
from robosuite.controllers.parts.arm.osc import OperationalSpaceController
import robosuite.utils.transform_utils as T


class OperationalSpaceControllerQuat(OperationalSpaceController):
    """
    A quaternion-based variant of Operational Space Controller (OSC).
    Input action: Δxyz (3) + Δquat (4)
    Total control_dim = 7 (without gripper)
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 重写 control_dim 为 7
        self.control_dim = 7
        
        # 🔧 修复：重新初始化 input/output 限制为 7 维
        # 保存原始值
        original_input_max = self.input_max
        original_input_min = self.input_min  
        original_output_max = self.output_max
        original_output_min = self.output_min
        
        # 如果是标量，扩展为 6 维的数组
        if not isinstance(original_input_max, np.ndarray):
            original_input_max = np.array([original_input_max] * 6)
        if not isinstance(original_input_min, np.ndarray):
            original_input_min = np.array([original_input_min] * 6)
            
        # 添加第 7 维（四元数）的限制
        # 四元数的界限通常是 [-1, 1]
        self.input_max = np.append(original_input_max, 1.0)
        self.input_min = np.append(original_input_min, -1.0)
        
        # output_max/min 需要类似处理
        if not isinstance(original_output_max, np.ndarray):
            # 默认值：位置 3 维 + 姿态 3 维
            original_output_max = np.array([0.05] * 3 + [0.5] * 3)
        if not isinstance(original_output_min, np.ndarray):
            original_output_min = np.array([-0.05] * 3 + [-0.5] * 3)
            
        # 添加第 7 维（四元数）的输出界限
        # 四元数的增量界限
        self.output_max = np.append(original_output_max, 1.0)
        self.output_min = np.append(original_output_min, -1.0)
        
        # 更新 name_suffix
        self.name_suffix = "QUAT"

    def set_goal(self, action):
        """
        Sets goal position/orientation using Δxyz + Δquat.
        """
        self.update()

        if self.input_type == "delta":
            delta = self.scale_action(action)
            delta_pos = delta[:3]
            delta_quat = delta[3:7]
            delta_quat = delta_quat / np.linalg.norm(delta_quat)

            # Compute goal position
            self.goal_pos = self.compute_goal_pos(delta_pos)

            # Compute goal orientation using quaternion
            self.goal_ori = self.compute_goal_ori_from_quat(delta_quat)

        elif self.input_type == "absolute":
            abs_pos = action[:3]
            abs_quat = action[3:7] / np.linalg.norm(action[3:7])
            self.goal_pos = abs_pos
            self.goal_ori = T.quat2mat(abs_quat)

        else:
            raise ValueError(f"Unsupported input_type {self.input_type}")

        # Reset interpolators if present
        if self.interpolator_pos is not None:
            self.interpolator_pos.set_goal(self.goal_pos)
        if self.interpolator_ori is not None:
            self.ori_ref = np.array(self.ref_ori_mat)
            self.interpolator_ori.set_goal(
                self.orientation_error(self.goal_ori, self.ori_ref)
            )
            self.relative_ori = np.zeros(3)

    def compute_goal_ori_from_quat(self, delta_quat, goal_update_mode=None):
        """
        Compute new goal orientation using quaternion delta.
        """
        if goal_update_mode is None:
            goal_update_mode = self._goal_update_mode
        assert goal_update_mode in ["achieved", "desired"]

        rotation_mat_error = T.quat2mat(delta_quat)

        if self.goal_ori is None:
            if self.input_ref_frame == "base":
                self.goal_ori = self.goal_origin_to_eef_pose()[:3, :3]
            elif self.input_ref_frame == "world":
                self.goal_ori = self.ref_ori_mat
            else:
                raise ValueError

        if goal_update_mode == "desired":
            goal_ori = np.dot(rotation_mat_error, self.goal_ori)
        elif goal_update_mode == "achieved":
            if self.input_ref_frame == "base":
                curr_ori = self.goal_origin_to_eef_pose()[:3, :3]
            elif self.input_ref_frame == "world":
                curr_ori = self.ref_ori_mat
            else:
                raise ValueError
            goal_ori = np.dot(rotation_mat_error, curr_ori)
        else:
            raise ValueError

        return goal_ori