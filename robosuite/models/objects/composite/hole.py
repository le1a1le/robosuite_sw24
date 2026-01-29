import numpy as np

from robosuite.models.objects import CompositeObject
from robosuite.utils.mjcf_utils import add_to_dict, CustomMaterial,array_to_string


class HoleObjectComposite(CompositeObject):
    """
    Hole object composed of multiple box geoms.
    Matches XML:
      hole_g0..hole_g4 + hole_default_site
    """

    def __init__(
        self,
        name,
        rgba=(0.5, 0.0, 0.0, 1.0),
        material="hole_plate_mat",
        density=1.2,
        friction=(1, 0.005 ,0.0001),
        condim=4,
        joints="default",
        use_material=True,
    ):
        self._name = name
        self._rgba = rgba
        self._material = material if use_material else None
        self._density = density
        self._friction = friction
        self._condim = condim
        self._joints = joints
        self._important_sites = {}

        super().__init__(**self._get_geom_attrs())

        # ✅ 添加材质定义（如果需要）
        if self._material:
            tex_attrib = {"type": "cube"}
            mat_attrib = {
                "texrepeat": "1 1",
                "specular": "0.4",
                "shininess": "0.1",
            }
            # 根据材质名称选择合适的纹理
            # 你可以根据需要修改纹理类型
            texture_name = "WoodRed"  # 或者 "WoodRed", "WoodGreen" 等
            material_obj = CustomMaterial(
                texture=texture_name,
                tex_name=f"{self._material}_tex",
                mat_name=self._material,
                tex_attrib=tex_attrib,
                mat_attrib=mat_attrib,
            )
            self.append_material(material_obj)

    def _get_geom_attrs(self):
        # Bounding box half-size centered at origin, covering all geoms
        # x extent: max(|-0.105|, |0.024|) -> 0.105
        # y extent: max(|-0.024|, |0.024|) -> 0.024
        # z extent: max(|-0.0295|, |0.05|) -> 0.05
        total_size = np.array([0.105, 0.024, 0.05])

        base_args = {
            "name": self._name,
            "total_size": total_size,
            "locations_relative_to_center": True,
            "obj_types": "all",
            "joints": self._joints,
        }

        obj_args = {}
        site_attrs = []  # ✅ 初始化 site 列表

        # Helper to add one box geom
        def add_box(name, pos, size):
            add_to_dict(
                dic=obj_args,
                geom_types="box",
                geom_locations=pos,
                geom_quats=(1, 0, 0, 0),
                geom_sizes=np.array(size),
                geom_names=name,
                geom_rgbas=None if self._material else self._rgba,
                geom_materials=self._material,
                geom_frictions=self._friction,
                geom_condims=self._condim,
                density=self._density,
            )

        # geoms from XML (size is half-size for box)
        add_box("g0", (-0.06, 0, 0.01), (0.045, 0.024, 0.04))
        add_box("g1", (0.022, 0, 0.01), (0.002, 0.024, 0.04))
        add_box("g2", (0, 0.022, 0.01), (0.02, 0.002, 0.04))
        add_box("g3", (0, -0.022, 0.01), (0.02, 0.002, 0.04))
        add_box("g4", (0, 0, -0.0275), (0.024, 0.024, 0.002))

                # ✅ 添加 center_site
        center_site = self.get_site_attrib_template()
        center_site.update({
            "name": "center",
            "pos": array_to_string(np.array([0., 0, 0.01])),
            "size": "0.005",
            "rgba": "1 0 0 1",  # 红色半透明，便于可视化
        })
        site_attrs.append(center_site)
        self._important_sites["center"] = self.naming_prefix + "center"

        # ✅ 添加 handle_site
        handle_site = self.get_site_attrib_template()
        handle_site.update({
            "name": "handle",
            "pos": array_to_string(np.array([-0.06, 0, 0.01])),
            "size": "0.005",
            "rgba": "0 1 0 1",  # 绿色半透明，便于可视化
        })
        site_attrs.append(handle_site)
        self._important_sites["handle"] = self.naming_prefix + "handle"

        obj_args.update(base_args)
        obj_args["sites"] = site_attrs  # ✅ 添加 sites 到返回参数
        return obj_args

    @property
    def important_sites(self):
        """
        Returns:
            dict: In addition to any default sites for this object, also provides:
                :`'center'`: Name of center location site
                :`'handle'`: Name of handle location site
        """
        # Get dict from super call and add to it
        dic = super().important_sites
        dic.update(self._important_sites)
        return dic