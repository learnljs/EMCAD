"""分割任务的联合图像/掩码变换。"""

import math
import numbers
import random

import numpy as np
from PIL import Image, ImageOps


class Compose(object):
    """将多个联合变换串联执行。"""

    def __init__(self, transforms):
        """初始化变换列表。

        参数:
            transforms: 可调用对象列表，输入为 (img, mask)。
        """
        self.transforms = transforms

    def __call__(self, img, mask):
        """依次应用所有变换。

        参数:
            img: PIL 图像。
            mask: PIL 掩码。

        返回:
            变换后的 (img, mask)。
        """
        assert img.size == mask.size
        for transform in self.transforms:
            img, mask = transform(img, mask)
        return img, mask


class RandomCrop(object):
    """随机裁剪图像与掩码。"""

    def __init__(self, size, padding=0):
        """初始化裁剪参数。

        参数:
            size: 裁剪尺寸（int 或 (h, w)）。
            padding: 先进行边缘填充的大小。
        """
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = size
        self.padding = padding

    def __call__(self, img, mask):
        """执行随机裁剪。

        参数:
            img: PIL 图像。
            mask: PIL 掩码。

        返回:
            裁剪后的 (img, mask)。
        """
        if self.padding > 0:
            img = ImageOps.expand(img, border=self.padding, fill=0)
            mask = ImageOps.expand(mask, border=self.padding, fill=0)

        assert img.size == mask.size
        w, h = img.size
        th, tw = self.size
        if w == tw and h == th:
            return img, mask
        if w < tw or h < th:
            return (
                img.resize((tw, th), Image.BILINEAR),
                mask.resize((tw, th), Image.NEAREST),
            )

        x1 = random.randint(0, w - tw)
        y1 = random.randint(0, h - th)
        return (
            img.crop((x1, y1, x1 + tw, y1 + th)),
            mask.crop((x1, y1, x1 + tw, y1 + th)),
        )


class CenterCrop(object):
    """中心裁剪图像与掩码。"""

    def __init__(self, size):
        """初始化裁剪参数。

        参数:
            size: 裁剪尺寸（int 或 (h, w)）。
        """
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = size

    def __call__(self, img, mask):
        """执行中心裁剪。

        参数:
            img: PIL 图像。
            mask: PIL 掩码。

        返回:
            裁剪后的 (img, mask)。
        """
        assert img.size == mask.size
        w, h = img.size
        th, tw = self.size
        x1 = int(round((w - tw) / 2.0))
        y1 = int(round((h - th) / 2.0))
        return (
            img.crop((x1, y1, x1 + tw, y1 + th)),
            mask.crop((x1, y1, x1 + tw, y1 + th)),
        )


class RandomHorizontallyFlip(object):
    """随机水平翻转图像与掩码。"""

    def __call__(self, img, mask):
        """以 50% 概率水平翻转。

        参数:
            img: PIL 图像。
            mask: PIL 掩码。

        返回:
            变换后的 (img, mask)。
        """
        if random.random() < 0.5:
            return (
                img.transpose(Image.FLIP_LEFT_RIGHT),
                mask.transpose(Image.FLIP_LEFT_RIGHT),
            )
        return img, mask


class FreeScale(object):
    """将图像与掩码缩放到指定大小。"""

    def __init__(self, size):
        """初始化目标尺寸。

        参数:
            size: 目标尺寸 (h, w)。
        """
        self.size = tuple(reversed(size))

    def __call__(self, img, mask):
        """执行缩放。

        参数:
            img: PIL 图像。
            mask: PIL 掩码。

        返回:
            缩放后的 (img, mask)。
        """
        assert img.size == mask.size
        return (
            img.resize(self.size, Image.BILINEAR),
            mask.resize(self.size, Image.NEAREST),
        )


class Scale(object):
    """按长边缩放并保持宽高比。"""

    def __init__(self, size):
        """初始化缩放尺寸。

        参数:
            size: 长边目标尺寸。
        """
        self.size = size

    def __call__(self, img, mask):
        """按比例缩放。

        参数:
            img: PIL 图像。
            mask: PIL 掩码。

        返回:
            缩放后的 (img, mask)。
        """
        assert img.size == mask.size
        w, h = img.size
        if (w >= h and w == self.size) or (h >= w and h == self.size):
            return img, mask
        if w > h:
            ow = self.size
            oh = int(self.size * h / w)
            return (
                img.resize((ow, oh), Image.BILINEAR),
                mask.resize((ow, oh), Image.NEAREST),
            )
        oh = self.size
        ow = int(self.size * w / h)
        return (
            img.resize((ow, oh), Image.BILINEAR),
            mask.resize((ow, oh), Image.NEAREST),
        )


class RandomSizedCrop(object):
    """随机尺寸裁剪增强。"""

    def __init__(self, size):
        """初始化裁剪大小。

        参数:
            size: 输出尺寸。
        """
        self.size = size

    def __call__(self, img, mask):
        """执行随机尺寸裁剪。

        参数:
            img: PIL 图像。
            mask: PIL 掩码。

        返回:
            裁剪并缩放后的 (img, mask)。
        """
        assert img.size == mask.size
        for _ in range(10):
            area = img.size[0] * img.size[1]
            target_area = random.uniform(0.45, 1.0) * area
            aspect_ratio = random.uniform(0.5, 2)

            w = int(round(math.sqrt(target_area * aspect_ratio)))
            h = int(round(math.sqrt(target_area / aspect_ratio)))

            if random.random() < 0.5:
                w, h = h, w

            if w <= img.size[0] and h <= img.size[1]:
                x1 = random.randint(0, img.size[0] - w)
                y1 = random.randint(0, img.size[1] - h)

                img = img.crop((x1, y1, x1 + w, y1 + h))
                mask = mask.crop((x1, y1, x1 + w, y1 + h))
                assert img.size == (w, h)

                return (
                    img.resize((self.size, self.size), Image.BILINEAR),
                    mask.resize((self.size, self.size), Image.NEAREST),
                )

        scale = Scale(self.size)
        crop = CenterCrop(self.size)
        return crop(*scale(img, mask))


class RandomRotate(object):
    """随机旋转图像与掩码。"""

    def __init__(self, degree):
        """初始化旋转角度范围。

        参数:
            degree: 最大旋转角度。
        """
        self.degree = degree

    def __call__(self, img, mask):
        """执行随机旋转。

        参数:
            img: PIL 图像。
            mask: PIL 掩码。

        返回:
            旋转后的 (img, mask)。
        """
        rotate_degree = random.random() * 2 * self.degree - self.degree
        return (
            img.rotate(rotate_degree, Image.BILINEAR),
            mask.rotate(rotate_degree, Image.NEAREST),
        )


class RandomSized(object):
    """随机缩放后再裁剪。"""

    def __init__(self, size):
        """初始化尺寸参数。

        参数:
            size: 目标尺寸。
        """
        self.size = size
        self.scale = Scale(self.size)
        self.crop = RandomCrop(self.size)

    def __call__(self, img, mask):
        """执行随机缩放与裁剪。

        参数:
            img: PIL 图像。
            mask: PIL 掩码。

        返回:
            变换后的 (img, mask)。
        """
        assert img.size == mask.size

        w = int(random.uniform(0.5, 2) * img.size[0])
        h = int(random.uniform(0.5, 2) * img.size[1])

        img, mask = (
            img.resize((w, h), Image.BILINEAR),
            mask.resize((w, h), Image.NEAREST),
        )

        return self.crop(*self.scale(img, mask))


class SlidingCropOld(object):
    """旧版滑窗裁剪实现。"""

    def __init__(self, crop_size, stride_rate, ignore_label):
        """初始化滑窗裁剪参数。"""
        self.crop_size = crop_size
        self.stride_rate = stride_rate
        self.ignore_label = ignore_label

    def _pad(self, img, mask):
        """将数组填充到裁剪尺寸。"""
        h, w = img.shape[:2]
        pad_h = max(self.crop_size - h, 0)
        pad_w = max(self.crop_size - w, 0)
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), "constant")
        mask = np.pad(
            mask,
            ((0, pad_h), (0, pad_w)),
            "constant",
            constant_values=self.ignore_label,
        )
        return img, mask

    def __call__(self, img, mask):
        """执行滑窗裁剪并返回切片列表。"""
        assert img.size == mask.size

        w, h = img.size
        long_size = max(h, w)

        img = np.array(img)
        mask = np.array(mask)

        if long_size > self.crop_size:
            stride = int(math.ceil(self.crop_size * self.stride_rate))
            h_step_num = int(math.ceil((h - self.crop_size) / float(stride))) + 1
            w_step_num = int(math.ceil((w - self.crop_size) / float(stride))) + 1
            img_sublist, mask_sublist = [], []
            for yy in xrange(h_step_num):
                for xx in xrange(w_step_num):
                    sy, sx = yy * stride, xx * stride
                    ey, ex = sy + self.crop_size, sx + self.crop_size
                    img_sub = img[sy:ey, sx:ex, :]
                    mask_sub = mask[sy:ey, sx:ex]
                    img_sub, mask_sub = self._pad(img_sub, mask_sub)
                    img_sublist.append(
                        Image.fromarray(img_sub.astype(np.uint8)).convert("RGB")
                    )
                    mask_sublist.append(
                        Image.fromarray(mask_sub.astype(np.uint8)).convert("P")
                    )
            return img_sublist, mask_sublist
        img, mask = self._pad(img, mask)
        img = Image.fromarray(img.astype(np.uint8)).convert("RGB")
        mask = Image.fromarray(mask.astype(np.uint8)).convert("P")
        return img, mask


class SlidingCrop(object):
    """滑窗裁剪并返回切片元信息。"""

    def __init__(self, crop_size, stride_rate, ignore_label):
        """初始化滑窗裁剪参数。"""
        self.crop_size = crop_size
        self.stride_rate = stride_rate
        self.ignore_label = ignore_label

    def _pad(self, img, mask):
        """填充到裁剪尺寸并返回原始尺寸。"""
        h, w = img.shape[:2]
        pad_h = max(self.crop_size - h, 0)
        pad_w = max(self.crop_size - w, 0)
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), "constant")
        mask = np.pad(
            mask,
            ((0, pad_h), (0, pad_w)),
            "constant",
            constant_values=self.ignore_label,
        )
        return img, mask, h, w

    def __call__(self, img, mask):
        """执行滑窗裁剪。

        返回:
            图像切片列表、掩码切片列表与切片信息。
        """
        assert img.size == mask.size

        w, h = img.size
        long_size = max(h, w)

        img = np.array(img)
        mask = np.array(mask)

        if long_size > self.crop_size:
            stride = int(math.ceil(self.crop_size * self.stride_rate))
            h_step_num = int(math.ceil((h - self.crop_size) / float(stride))) + 1
            w_step_num = int(math.ceil((w - self.crop_size) / float(stride))) + 1
            img_slices, mask_slices, slices_info = [], [], []
            for yy in range(h_step_num):
                for xx in range(w_step_num):
                    sy, sx = yy * stride, xx * stride
                    ey, ex = sy + self.crop_size, sx + self.crop_size
                    img_sub = img[sy:ey, sx:ex, :]
                    mask_sub = mask[sy:ey, sx:ex]
                    img_sub, mask_sub, sub_h, sub_w = self._pad(img_sub, mask_sub)
                    img_slices.append(
                        Image.fromarray(img_sub.astype(np.uint8)).convert("RGB")
                    )
                    mask_slices.append(
                        Image.fromarray(mask_sub.astype(np.uint8)).convert("P")
                    )
                    slices_info.append([sy, ey, sx, ex, sub_h, sub_w])
            return img_slices, mask_slices, slices_info
        img, mask, sub_h, sub_w = self._pad(img, mask)
        img = Image.fromarray(img.astype(np.uint8)).convert("RGB")
        mask = Image.fromarray(mask.astype(np.uint8)).convert("P")
        return [img], [mask], [[0, sub_h, 0, sub_w, sub_h, sub_w]]
