from typing import Sequence

import numpy as np

from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.utils.mjcf_utils import xml_path_completion
class PGI40GripperBase(GripperModel):
    """
    Simple driver for PGI/PGI140-style two-finger gripper.
    - 默认使用 assets/grippers/pgi140_gripper.xml（请确保文件存在）
    - 将用户 action 映射为与 gripper dof 大小一致的目标值（-1..1 -> 直接映射）
    - 返回初始关节位置为 0 向量
    """

    def __init__(self, idn=0):
        super().__init__(xml_path_completion("grippers/pgi140_gripper.xml"), idn=idn)
        self.current_action = np.zeros(self.dof)

    def format_action(self, action):
        return action


    @property
    def init_qpos(self):
        return np.array([0.04, -0.04])

    @property
    def dof(self):
        return 2


    @property
    def _important_geoms(self):
        """
        列出此 gripper 的关键 geom 名称，供碰撞/可视化筛选使用。
        名称应与 pgi140_gripper.xml 中的 geom/mesh 名称一致。
        """
        return {
            "left_finger": ["finger1_link"],
            "right_finger": ["finger2_link"],
            "left_fingerpad": ["tip1_collision"],  # 添加这一行
            "right_fingerpad": ["tip2_collision"]  # 添加这一行
        }

class PGI40Gripper(PGI40GripperBase):
    """
    Modifies PGI40GripperBase to only take one action.
    """
    def format_action(self, action):
        """
        Maps continuous action into binary output
        -1 => open, 1 => closed

        Args:
            action (np.array): gripper-specific action

        Raises:
            AssertionError: [Invalid action dimension size]
        """
        assert len(action) == 1
        self.current_action = np.clip(
            self.current_action + np.array([1.0, -1.0]) * self.speed * np.sign(action), -1.0, 1.0
        )
        return self.current_action

    @property
    def speed(self):
        return 0.2

    @property
    def dof(self):
        return 1