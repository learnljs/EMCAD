"""Synapse 数据集相关工具。"""

import os
import random

import h5py
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset


def random_rot_flip(image, label):
    """随机旋转并翻转增强。

    参数:
        image: 输入图像数组。
        label: 标签数组。

    返回:
        变换后的 (image, label)。
    """
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    """随机角度旋转增强。

    参数:
        image: 输入图像数组。
        label: 标签数组。

    返回:
        变换后的 (image, label)。
    """
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    """随机增强与缩放生成器。"""

    def __init__(self, output_size):
        """初始化输出尺寸。

        参数:
            output_size: (H, W) 目标尺寸。
        """
        self.output_size = output_size

    def __call__(self, sample):
        """对样本进行增强与缩放。

        参数:
            sample: 包含 'image' 与 'label' 的字典。

        返回:
            变换后的样本字典。
        """
        image, label = sample["image"], sample["label"]

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(
                image,
                (self.output_size[0] / x, self.output_size[1] / y),
                order=3,
            )
            label = zoom(
                label,
                (self.output_size[0] / x, self.output_size[1] / y),
                order=0,
            )
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))
        sample = {"image": image, "label": label.long()}
        return sample


class Synapse_dataset(Dataset):
    """Synapse 数据集的 PyTorch Dataset。"""

    def __init__(self, base_dir, list_dir, split, nclass=9, transform=None):
        """初始化数据集。

        参数:
            base_dir: 数据集根目录。
            list_dir: 列表文件目录。
            split: 划分名称。
            nclass: 类别数。
            transform: 可选的数据增强。
        """
        self.transform = transform
        self.split = split
        list_path = os.path.join(list_dir, self.split + ".txt")
        self.sample_list = open(list_path).readlines()
        self.data_dir = base_dir
        self.nclass = nclass

    def __len__(self):
        """返回样本数量。"""
        return len(self.sample_list)

    def __getitem__(self, idx):
        """按索引读取样本。

        参数:
            idx: 样本索引。

        返回:
            包含 image、label 与 case_name 的字典。
        """
        if self.split == "train":
            slice_name = self.sample_list[idx].strip("\n")
            data_path = os.path.join(self.data_dir, slice_name + ".npz")
            data = np.load(data_path)
            image, label = data["image"], data["label"]
        else:
            vol_name = self.sample_list[idx].strip("\n")
            filepath = self.data_dir + "/{}.npy.h5".format(vol_name)
            data = h5py.File(filepath)
            image, label = data["image"][:], data["label"][:]

        if self.nclass == 9:
            label[label == 5] = 0
            label[label == 9] = 0
            label[label == 10] = 0
            label[label == 12] = 0
            label[label == 13] = 0
            label[label == 11] = 5

        sample = {"image": image, "label": label}
        if self.transform:
            sample = self.transform(sample)
        sample["case_name"] = self.sample_list[idx].strip("\n")
        return sample
