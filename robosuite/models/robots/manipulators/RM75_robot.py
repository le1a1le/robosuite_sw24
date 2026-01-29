import numpy as np

from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.utils.mjcf_utils import xml_path_completion


class RM75(ManipulatorModel):
    """
    UR5e is a sleek and elegant new robot created by Universal Robots

    Args:
        idn (int or str): Number or some other unique identification string for this robot instance
    """

    arms = ["right"]

    def __init__(self, idn=0):
        super().__init__(xml_path_completion("robots/RM75_6f/rm75.xml"), idn=idn)
        self.set_joint_attribute(attrib="damping",values=np.array([20.9,20.9,20.9,20.9, 20.9, 9.9,9.9]))
        self.set_joint_attribute(attrib="frictionloss", values=np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.1, 0.1]))

    @property
    def default_base(self):
        return "NullBase"

    @property
    def default_gripper(self):
        return {"right": "Robotiq85Gripper"}

    @property
    def default_controller_config(self):
        return {"right": "default_RM75"}

    @property
    def init_qpos(self):
        return np.array([0, np.pi/4, 0.00, np.pi/4, 0.00, np.pi/3, 0])

    @property
    def base_xpos_offset(self):
        return {
            "bins": (-0.5, -0.1, 0),
            "empty": (-0.6, 0, 0),
            "table": lambda table_length: (-0.16 - table_length / 2, 0, 0),
        }

    @property
    def top_offset(self):
        return np.array((0, 0, 1.2))

    @property
    def _horizontal_radius(self):
        return 0.65

    @property
    def arm_type(self):
        return "single"
