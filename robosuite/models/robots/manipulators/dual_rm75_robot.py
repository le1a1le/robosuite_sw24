import numpy as np

from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.utils.mjcf_utils import xml_path_completion


class DualRM75(ManipulatorModel):
    """
     is a hunky bimanual robot designed by Rethink Robotics.

    Args:
        idn (int or str): Number or some other unique identification string for this robot instance
    """

    arms = ["right", "left"]
    def __init__(self, idn=0):
        super().__init__(xml_path_completion("robots/RM75_6f/realman_dual_rm75.xml"), idn=idn)
        self.set_joint_attribute(attrib="damping",values=np.array([20.9,20.9,20.9,20.9, 20.9, 9.9,9.9 ,20.9,20.9,20.9,20.9, 20.9, 9.9,9.9 ]))
        self.set_joint_attribute(attrib="frictionloss", values=np.array([5.2, 5.2, 5.2, 5.2, 5.2, 5.1, 5.1 ,5.2, 5.2, 5.2, 5.2, 5.2, 5.1, 5.1 ]))

    @property
    def default_base(self):
        return "NullBase"

    @property
    def default_gripper(self):
        """
        Since this is bimanual robot, returns dict with `'right'`, `'left'` keywords corresponding to their respective
        values

        Returns:
            dict: Dictionary containing arm-specific gripper names
        """
        return {"right": "PGI140Gripper", "left": "PGI140Gripper"}

    @property
    def default_controller_config(self):
        """
        Since this is bimanual robot, returns dict with `'right'`, `'left'` keywords corresponding to their respective
        values

        Returns:
            dict: Dictionary containing arm-specific default controller config names
        """
        return {"right": "osc_pose", "left": "osc_pose"}

    @property
    def init_qpos(self):
        """
        Since this is bimanual robot, returns [right, left] array corresponding to respective values

        Note that this is a pose such that the arms are half extended

        Returns:
            np.array: default initial qpos for the right, left arms
        """
        # [right, left]
        # Arms half extended
        return np.array(
            [0.412 ,-0.134 , 3.107  ,1.49  , 0.558,  1.182, -0.137,  
            0.109, -0.399, -3.107, 1.481, -0.68 ,  1.232 , 0.583]
        )

    @property
    def base_xpos_offset(self):
        return {
            "bins": (-0.5, -0.1, 0),
            "empty": (-0.29, 0, 0),
            "table": lambda table_length: (-0.26 - table_length / 2, 0, 0),
        }

    @property
    def top_offset(self):
        return np.array((0, 0, 1.0))

    @property
    def _horizontal_radius(self):
        return 0.5

    @property
    def arm_type(self):
        return "bimanual"

    @property
    def _eef_name(self):
        """
        Since this is bimanual robot, returns dict with `'right'`, `'left'` keywords corresponding to their respective
        values

        Returns:
            dict: Dictionary containing arm-specific eef names
        """
        return {"right": "right_hand", "left": "left_hand"}
