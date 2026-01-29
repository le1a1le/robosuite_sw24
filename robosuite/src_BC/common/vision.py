import torch
import torch.nn as nn
import torchvision

# torchvision.disable_beta_transforms_warning()

from torchvision import transforms

# from torchvision.transforms import v2 as transforms
from ipdb import set_trace as bp  # noqa


class FrontCameraTransform(nn.Module):
    def __init__(self, mode="train"):
        super().__init__()
        self.mode = mode

        margin = 20 #边缘裁减边距
        crop_size = (224, 224) # 最终输出图像尺寸
        input_size = (240, 320)# 输入图像尺寸，硬编码

        self.transform_train = transforms.Compose(  # 训练模式，包含数据增强
            [
                 transforms.Lambda(lambda x: x / 255.0),
                transforms.ColorJitter( # 数据增强，颜色抖动，亮度，对比度，饱和度
                    brightness=0.3, contrast=0.3, saturation=0.3, hue=0.3
                ),
                transforms.GaussianBlur(kernel_size=5, sigma=(0.01, 2.0)),#高斯模糊
                transforms.CenterCrop((input_size[0], input_size[1] - 2 * margin)),#中心裁减
                transforms.RandomCrop(crop_size), # 随机裁减，从（240x240中随机裁减一块224x224的区域）
                 transforms.Lambda(lambda x: x * 255.0),
            ]
        )
        self.transform_eval = transforms.CenterCrop(crop_size) #评估模式，无数据增强保证结果可复线

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[2:] == (240, 320), f"Invalid input shape: {x.shape}"
        if self.mode == "train":
            return self.transform_train(x)
        elif self.mode == "eval":
            return self.transform_eval(x)

        raise ValueError(f"Invalid mode: {self.mode}")

    def train(self, mode=True):
        super().train(mode)
        self.mode = "train" if mode else "eval"

    def eval(self):
        super().eval()
        self.mode = "eval"


class WristCameraTransform(nn.Module):
    def __init__(self, mode="train"):
        super().__init__()
        self.mode = mode

        self.transform_train = transforms.Compose(
            [
                 transforms.Lambda(lambda x: x / 255.0),
                transforms.ColorJitter(
                    brightness=0.3, contrast=0.3, saturation=0.3, hue=0.3
                ),
                transforms.GaussianBlur(kernel_size=5, sigma=(0.01, 2.0)),
                transforms.Resize((224, 224), antialias=True),
                 transforms.Lambda(lambda x: x * 255.0),
            ]
        )
        self.transform_eval = transforms.Resize((224, 224), antialias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "train":
            return self.transform_train(x)
        elif self.mode == "eval":
            return self.transform_eval(x)

        raise ValueError(f"Invalid mode: {self.mode}")

    def train(self, mode=True):
        super().train(mode)
        self.mode = "train" if mode else "eval"

    def eval(self):
        super().eval()
        self.mode = "eval"
