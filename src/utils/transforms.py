"""图像与掩码的预处理变换。"""

import random

import numpy as np
import torch
from PIL import Image, ImageFilter
from skimage.filters import gaussian


class RandomVerticalFlip(object):
    """以 50% 概率对 PIL 图像进行垂直翻转。"""

    def __call__(self, img):
        """对 PIL 图像应用变换。

        参数:
            img: 待处理的 PIL 图像。

        返回:
            触发时返回翻转图像，否则返回原图。
        """
        if random.random() < 0.5:
            return img.transpose(Image.FLIP_TOP_BOTTOM)
        return img


class DeNormalize(object):
    """使用均值与方差对张量做反归一化。"""

    def __init__(self, mean, std):
        """初始化反归一化参数。

        参数:
            mean: 各通道均值序列。
            std: 各通道标准差序列。
        """
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        """原地反归一化。

        参数:
            tensor: 形状为 (C, H, W) 的张量。

        返回:
            反归一化后的张量。
        """
        for t, m, s in zip(tensor, self.mean, self.std):
            t.mul_(s).add_(m)
        return tensor


class MaskToTensor(object):
    """将 PIL 掩码转换为 long 类型张量。"""

    def __call__(self, img):
        """将 PIL 掩码图像转换为张量。

        参数:
            img: PIL 掩码图像。

        返回:
            long 类型的张量。
        """
        return torch.from_numpy(np.array(img, dtype=np.int32)).long()


class FreeScale(object):
    """将图像缩放到指定尺寸。"""

    def __init__(self, size, interpolation=Image.BILINEAR):
        """初始化缩放参数。

        参数:
            size: 目标尺寸 (h, w)。
            interpolation: PIL 插值模式。
        """
        self.size = tuple(reversed(size))  # 尺寸为 (h, w)
        self.interpolation = interpolation

    def __call__(self, img):
        """缩放图像到目标尺寸。

        参数:
            img: PIL 图像。

        返回:
            缩放后的图像。
        """
        return img.resize(self.size, self.interpolation)


class FlipChannels(object):
    """反转通道顺序（RGB 与 BGR 互换）。"""

    def __call__(self, img):
        """反转图像通道顺序。

        参数:
            img: PIL 图像。

        返回:
            通道顺序反转后的图像。
        """
        img = np.array(img)[:, :, ::-1]
        return Image.fromarray(img.astype(np.uint8))


class RandomGaussianBlur(object):
    """使用随机 sigma 进行高斯模糊。"""

    def __call__(self, img):
        """对图像应用随机高斯模糊。

        参数:
            img: PIL 图像。

        返回:
            模糊后的图像。
        """
        sigma = 0.15 + random.random() * 1.15
        blurred_img = gaussian(np.array(img), sigma=sigma, multichannel=True)
        blurred_img *= 255
        return Image.fromarray(blurred_img.astype(np.uint8))
