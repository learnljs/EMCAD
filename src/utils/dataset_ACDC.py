"""ACDC 数据集的 Dataset 实现。"""

import os

import numpy as np
from torch.utils.data import Dataset


class ACDCdataset(Dataset):
    """用于 ACDC 切片与体数据的 PyTorch Dataset。"""

    def __init__(self, base_dir, list_dir, split, transform=None):
        """初始化数据集路径与划分。

        参数:
            base_dir: 数据集根目录。
            list_dir: 列表文件目录。
            split: 划分名称，如 'train'、'valid'、'test'。
            transform: 可选的数据增强/变换。
        """
        self.transform = transform
        self.split = split
        list_path = os.path.join(list_dir, self.split + ".txt")
        self.sample_list = open(list_path).readlines()
        self.data_dir = base_dir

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
        if self.split == "train" or self.split == "valid":
            slice_name = self.sample_list[idx].strip("\n")
            data_path = os.path.join(self.data_dir, self.split, slice_name)
            data = np.load(data_path)
            image, label = data["img"], data["label"]
        else:
            vol_name = self.sample_list[idx].strip("\n")
            filepath = self.data_dir + "/{}".format(vol_name)
            data = np.load(filepath)
            image, label = data["img"], data["label"]

        sample = {"image": image, "label": label}
        if self.transform and self.split == "train":
            sample = self.transform(sample)
        sample["case_name"] = self.sample_list[idx].strip("\n")
        return sample
