import numpy as np

from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.utils.mjcf_utils import xml_path_completion


class DualUR5e(ManipulatorModel):
    """
    Dual UR5e bimanual robot.
    """

    arms = ["right", "left"]

    def __init__(self, idn=0):
        super().__init__(
            xml_path_completion("robots/dual_ur5e/dual_ur5e.xml"), idn=idn
        )

        self.set_joint_attribute(
            attrib="damping",
            values=np.array([10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10], dtype=np.float32)
        )
        self.set_joint_attribute(
            attrib="frictionloss",
            values=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)
        )

    @property
    def default_base(self):
        return "NullBase"

    @property
    def default_gripper(self):
        # Bimanual: per-arm default gripper
        return {"right": "PGI40Gripper", "left": "PGI40Gripper"}

    @property
    def default_controller_config(self):
        return {"right": "osc_pose", "left": "osc_pose"}

    @property
    def init_qpos(self):

        return np.array(
            [
        
          

           1.36, -1.01, 1.7, 4.35, 2.76 ,-0.563 ,
           -1.46 ,-2.07 ,-1.59 ,-1.59, 3.52, -2.21,

            ],
            dtype=np.float32,
        )

  
    @property
    def base_xpos_offset(self):
        return {
            "bins": (-0.5, -0.1, 0),
            "empty": (-0.29, 0, 0),
            "table": lambda table_length: (-0.5 - table_length / 2, 1, 0),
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
        return {"right": "right_hand", "left": "left_hand"}




