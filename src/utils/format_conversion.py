"""数据格式转换相关工具。"""

import os
import random
import shutil

from libtiff import TIFF
from scipy import misc


def tif2png(src_path, dst_path):
    """将 TIFF 文件转换为 PNG/JPG 格式。

    参数:
        src_path: 源 TIFF 路径。
        dst_path: 输出图像路径。

    返回:
        None。
    """
    tif = TIFF.open(src_path, mode="r")
    image = tif.read_image()
    misc.imsave(dst_path, image)


def data_split(src_list):
    """随机生成数据划分的索引列表。

    参数:
        src_list: 原始列表。

    返回:
        采样后的索引列表。
    """
    counter_list = random.sample(range(0, len(src_list)), 550)

    return counter_list


if __name__ == "__main__":
    src_dir = (
        "../Dataset/train_dataset/CVC-EndoSceneStill/CVC-612/"
        "test_split/masks_tif"
    )
    dst_dir = (
        "../Dataset/train_dataset/CVC-EndoSceneStill/CVC-612/test_split/masks"
    )

    os.makedirs(dst_dir, exist_ok=True)
    for img_name in os.listdir(src_dir):
        tif2png(
            os.path.join(src_dir, img_name),
            os.path.join(dst_dir, img_name.replace(".tif", ".png")),
        )
