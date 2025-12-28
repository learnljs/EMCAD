"""
心脏图像分割数据集加载模块。

该模块提供了用于心脏图像分割任务的PyTorch数据集类和数据加载器，
支持训练和测试阶段的心脏图像预处理与增强操作。
"""

import logging
import os
import random

import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
from PIL import Image

logger = logging.getLogger(__name__)


class PolypDataset(data.Dataset):
    """心脏图像分割数据集。"""

    def __init__(self, image_root, gt_root, trainsize, augmentations):
        """初始化心脏图像分割数据集与变换。

        参数:
            image_root: 心脏图像目录。
            gt_root: 心脏标注掩码目录。
            trainsize: 训练时统一的图像尺寸。
            augmentations: 是否启用数据增强（字符串标记）。
        """
        self.trainsize = trainsize
        self.augmentations = augmentations

        print(self.augmentations)

        self.images = [
            image_root + f
            for f in os.listdir(image_root)
            if f.endswith(".jpg") or f.endswith(".png")
        ]
        self.gts = [
            gt_root + f
            for f in os.listdir(gt_root)
            if f.endswith(".png") or f.endswith(".jpg")
        ]

        self.images = sorted(self.images)
        self.gts = sorted(self.gts)

        self.filter_files()
        self.size = len(self.images)

        if self.augmentations == "True":
            logger.info("Using RandomRotation, RandomFlip")
            self.img_transform = transforms.Compose(
                [
                    transforms.RandomRotation(
                        90, resample=False, expand=False, center=None, fill=None
                    ),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.Resize((self.trainsize, self.trainsize)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
                    ),
                ]
            )
            self.gt_transform = transforms.Compose(
                [
                    transforms.RandomRotation(
                        90, resample=False, expand=False, center=None, fill=None
                    ),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.Resize((self.trainsize, self.trainsize)),
                    transforms.ToTensor(),
                ]
            )
        else:
            print("no augmentation")
            self.img_transform = transforms.Compose(
                [
                    transforms.Resize((self.trainsize, self.trainsize)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
                    ),
                ]
            )
            self.gt_transform = transforms.Compose(
                [
                    transforms.Resize((self.trainsize, self.trainsize)),
                    transforms.ToTensor(),
                ]
            )

    def __getitem__(self, index):
        """读取单个训练样本并应用预处理。

        使用相同的随机种子确保图像和掩码应用相同的随机变换，
        以保持空间一致性。

        参数:
            index: 样本在数据集中的索引位置。

        返回:
            tuple: 包含预处理后的图像张量和对应掩码张量的元组。
                   图像张量形状为 (C, H, W)，掩码张量形状为 (1, H, W)。
        """
        image = self.rgb_loader(self.images[index])
        gt = self.binary_loader(self.gts[index])

        seed = np.random.randint(2147483647)
        random.seed(seed)
        torch.manual_seed(seed)
        if self.img_transform is not None:
            image = self.img_transform(image)

        random.seed(seed)
        torch.manual_seed(seed)
        if self.gt_transform is not None:
            gt = self.gt_transform(gt)
        return image, gt

    def filter_files(self):
        """筛选尺寸匹配的图像-掩码对。

        仅保留尺寸一致的图像和对应掩码，确保训练时不会因尺寸不匹配
        导致数据加载错误。
        """
        assert len(self.images) == len(self.gts)
        images = []
        gts = []
        for img_path, gt_path in zip(self.images, self.gts):
            img = Image.open(img_path)
            gt = Image.open(gt_path)
            if img.size == gt.size:
                images.append(img_path)
                gts.append(gt_path)
        self.images = images
        self.gts = gts

    def rgb_loader(self, path):
        """从文件路径读取并返回 RGB 格式图像。

        参数:
            path: 图像文件的完整路径。

        返回:
            PIL.Image.Image: RGB 模式的图像对象。
        """
        with open(path, "rb") as f:
            img = Image.open(f)
            return img.convert("RGB")

    def binary_loader(self, path):
        """从文件路径读取并返回灰度格式掩码。

        参数:
            path: 掩码图像文件的完整路径。

        返回:
            PIL.Image.Image: 灰度模式（L模式）的掩码图像对象。
        """
        with open(path, "rb") as f:
            img = Image.open(f)
            return img.convert("L")

    def convert2polar(self, img, gt):
        """将笛卡尔坐标系的图像和掩码转换为极坐标系表示。

        基于掩码的质心点进行坐标变换，可用于增强模型对径向特征的感知能力。

        参数:
            img: PIL Image 图像对象。
            gt: PIL Image 掩码对象。

        返回:
            tuple: 转换后的 (img, gt) 元组，均为极坐标表示形式。
        """
        center = polar_transformations.centroid(gt)
        img = polar_transformations.to_polar(img, center)
        gt = polar_transformations.to_polar(gt, center)
        return img, gt

    def resize(self, img, gt):
        """将图像和掩码尺寸调整至不小于 trainsize。

        如果图像尺寸小于 trainsize，则按比例放大以满足最小尺寸要求。
        图像使用双线性插值（BILINEAR），掩码使用最近邻插值（NEAREST）
        以保持边缘清晰。

        参数:
            img: PIL 图像对象。
            gt: PIL 掩码对象。

        返回:
            tuple: 调整后的 (img, gt) 元组。
        """
        assert img.size == gt.size
        w, h = img.size
        if h < self.trainsize or w < self.trainsize:
            h = max(h, self.trainsize)
            w = max(w, self.trainsize)
            return (
                img.resize((w, h), Image.BILINEAR),
                gt.resize((w, h), Image.NEAREST),
            )
        return img, gt

    def __len__(self):
        """返回数据集大小。"""
        return self.size


def get_loader(
    image_root,
    gt_root,
    batchsize,
    trainsize,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    augmentation=False,
):
    """构建心脏图像分割数据集的 DataLoader。

    参数:
        image_root: 心脏图像目录。
        gt_root: 心脏标注掩码目录。
        batchsize: 批大小。
        trainsize: 训练尺寸。
        shuffle: 是否打乱数据顺序。
        num_workers: 数据加载的进程数。
        pin_memory: 是否使用内存锁页以加速数据传输。
        augmentation: 是否启用数据增强。

    返回:
        torch.utils.data.DataLoader: 配置好的数据加载器实例。
    """
    dataset = PolypDataset(image_root, gt_root, trainsize, augmentation)
    data_loader = data.DataLoader(
        dataset=dataset,
        batch_size=batchsize,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return data_loader


class test_dataset(object):
    """用于心脏图像分割测试阶段的数据集包装类。

    提供按需加载心脏测试图像的功能，支持批量推理场景下的高效数据遍历。
    每次调用 load_data 方法会按顺序返回一个心脏样本。
    """

    def __init__(self, image_root, gt_root, testsize):
        """初始化心脏图像测试数据集。

        参数:
            image_root: 包含心脏测试图像的目录路径。
            gt_root: 包含心脏标注掩码的目录路径。
            testsize: 测试时统一的图像尺寸。
        """
        self.testsize = testsize
        self.images = [
            image_root + f
            for f in os.listdir(image_root)
            if f.endswith(".jpg") or f.endswith(".png")
        ]
        self.gts = [
            gt_root + f
            for f in os.listdir(gt_root)
            if f.endswith(".tif")
            or f.endswith(".png")
            or f.endswith(".jpg")
        ]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.testsize, self.testsize)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.gt_transform = transforms.ToTensor()
        self.size = len(self.images)
        self.index = 0

    def load_data(self):
        """加载并返回当前索引处的心脏测试样本。

        读取心脏图像和对应掩码，进行预处理，并返回带有样本名称的结果。
        调用后内部索引自动递增，指向下一个样本。

        返回:
            tuple: 包含以下元素的元组：
                   - image: 预处理后的心脏图像张量，形状为 (1, C, H, W)。
                   - gt: 心脏标注掩码张量，形状为 (1, H, W)。
                   - name: 心脏图像文件名（字符串），掩码文件名与其对应。
        """
        image = self.rgb_loader(self.images[self.index])
        image = self.transform(image).unsqueeze(0)
        gt = self.binary_loader(self.gts[self.index])
        name = self.images[self.index].split("/")[-1]
        if name.endswith(".jpg"):
            name = name.split(".jpg")[0] + ".png"
        self.index += 1
        return image, gt, name

    def rgb_loader(self, path):
        """从文件路径读取并返回 RGB 格式心脏图像。

        参数:
            path: 心脏图像文件的完整路径。

        返回:
            PIL.Image.Image: RGB 模式的图像对象。
        """
        with open(path, "rb") as f:
            img = Image.open(f)
            return img.convert("RGB")

    def binary_loader(self, path):
        """从文件路径读取并返回灰度格式心脏掩码。

        参数:
            path: 心脏标注掩码文件的完整路径。

        返回:
            PIL.Image.Image: 灰度模式（L模式）的掩码图像对象。
        """
        with open(path, "rb") as f:
            img = Image.open(f)
            return img.convert("L")
