import numpy as np

from robosuite.models.objects import CompositeObject
from robosuite.utils.mjcf_utils import add_to_dict, CustomMaterial


class PegObjectComposite(CompositeObject):
    """
    Peg object composed of cylinder geoms.
    Matches XML:
      <geom name="peg_g0" size="0.017 0.04" type="cylinder" rgba="0.5 0 0 1"/>
      <geom name="peg_g0_vis" size="0.017 0.04" type="cylinder" material="peg_greenwood_mat"/>
      <site name="peg_default_site" pos="0 0 0" size="0.002" rgba="1 0 0 1"/>
    """

    def __init__(
        self,
        name,
        size=(0.017, 0.04),  # (radius, half-length) -- mujoco cylinder size
        rgba=(0.5, 0.0, 0.0, 1.0),
        material="peg_greenwood_mat",
        density=None,
        friction=None,
        solref=None,
        solimp=None,
        joints="default",
        use_material=True,
    ):
        self._name = name
        self._size = size  # (radius, half-length)
        self._rgba = rgba
        self._material = material if use_material else None
        self._density = density if density is not None else 1.2
        self._friction = friction if friction is not None else (1, 0.005 ,0.0001)
        self._solref = solref if solref is not None else [-1,-1]
        self._solimp = solimp if solimp is not None else [0.9, 0.95, 0.001]
        self._joints = joints

        super().__init__(**self._get_geom_attrs())

        # ✅ 添加 WoodGreen 材质定义（如果需要）
        if self._material:
            tex_attrib = {"type": "cube"}
            mat_attrib = {
                "texrepeat": "1 1",
                "specular": "0.4",
                "shininess": "0.1",
            }
            material_obj = CustomMaterial(
                texture="WoodGreen",
                tex_name=f"{self._material}_tex",
                mat_name=self._material,
                tex_attrib=tex_attrib,
                mat_attrib=mat_attrib,
            )
            self.append_material(material_obj)

    def _get_geom_attrs(self):
        total_size = np.array([self._size[0], self._size[0], self._size[1]])

        base_args = {
            "name": self._name,
            "total_size": total_size,
            "locations_relative_to_center": True,
            "obj_types": "all",          # ✅ 让 CompositeObject 自动做 collision+visual
            "joints": self._joints,
            "duplicate_collision_geoms": False,  # ✅ 建议关掉，避免额外重复
        }

        obj_args = {}

        add_to_dict(
            dic=obj_args,
            geom_types="cylinder",
            geom_locations=(0, 0, 0),
            geom_quats=(1, 0, 0, 0),
            geom_sizes=np.array(self._size),      # (radius, half-length)
            geom_names="g0",
            geom_rgbas=None,                       # ✅ 让 visual geom 不写 rgba，材质更明显
            geom_materials=self._material,          # ✅ visual geom 会带 material
            geom_frictions=self._friction,
            geom_condims=1,
            density=self._density,
        )

        obj_args.update(base_args)
        return obj_args