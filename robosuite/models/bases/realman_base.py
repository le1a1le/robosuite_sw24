"""
Realman's dual-pillar style fixed base.

This mount loads the MJCF at bases/realman_base.xml, which provides a
central base body (base_link) and two support bodies (l1, l2). Two robots
can be positioned around this base using the provided mounting sites.
"""
import numpy as np

from robosuite.models.bases.mount_model import MountModel
from robosuite.utils.mjcf_utils import xml_path_completion


class RealmanBase(MountModel):
    """
    Realman dual-pillar fixed base.

    Args:
        idn (int or str): Unique ID for this mount instance
    """

    def __init__(self, idn=0):
        # Point to the custom MJCF base file
        super().__init__(xml_path_completion("bases/realman_base.xml"), idn=idn)

    @property
    def top_offset(self):
        """
        Small vertical offset applied when mounting a robot on top of this base.
        Tune if the robot visually interpenetrates with the base.
        """
        return np.array((0.0, 0.0, 0.0))

    @property
    def horizontal_radius(self):
        """
        Approximate horizontal radius around the central pillar where robots are placed.
        Used by some env helpers for default placement heuristics.
        """
        return 0.20
