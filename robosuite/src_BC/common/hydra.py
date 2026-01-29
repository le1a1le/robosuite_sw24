from omegaconf import OmegaConf


def to_native(obj):# 转换为python原生对象（字典或者列表）
    try:
        return OmegaConf.to_object(obj)
    except ValueError:
        return obj
