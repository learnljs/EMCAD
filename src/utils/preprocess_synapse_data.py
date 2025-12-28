"""将 Synapse 数据集预处理为 NPZ/H5 格式。"""

import logging
import os
from time import time

import h5py
import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)


def process_split(split, ct_path, seg_path, save_path, upper, lower):
    """处理一个数据划分并保存结果。

    参数:
        split: 划分名称（train/test）。
        ct_path: CT 图像目录。
        seg_path: 标注目录。
        save_path: 输出目录。
        upper: 上截断阈值。
        lower: 下截断阈值。
    """
    if not os.path.exists(save_path):
        os.mkdir(save_path)

    start_time = time()

    for ct_file in os.listdir(ct_path):
        ct = nib.load(os.path.join(ct_path, ct_file))
        seg = nib.load(os.path.join(seg_path, ct_file.replace("img", "label")))

        ct_array = ct.get_fdata()
        seg_array = seg.get_fdata()

        ct_array = np.clip(ct_array, lower, upper)
        ct_array = (ct_array - lower) / (upper - lower)

        ct_array = np.transpose(ct_array, (2, 0, 1))
        seg_array = np.transpose(seg_array, (2, 0, 1))

        print("file name:", ct_file)
        print("shape:", ct_array.shape)

        ct_number = ct_file.split(".")[0]
        if split == "test":
            new_ct_name = ct_number.replace("img", "case") + ".npy.h5"
            with h5py.File(os.path.join(save_path, new_ct_name), "w") as hf:
                hf.create_dataset("image", data=ct_array)
                hf.create_dataset("label", data=seg_array)
            continue

        for s_idx in range(ct_array.shape[0]):
            ct_array_s = ct_array[s_idx, :, :]
            seg_array_s = seg_array[s_idx, :, :]
            slice_no = "{:03d}".format(s_idx)
            new_ct_name = ct_number.replace("img", "case") + "_slice" + slice_no
            np.savez(
                os.path.join(save_path, new_ct_name),
                image=ct_array_s,
                label=seg_array_s,
            )

        logger.info("Processing completed in %.3f min", (time() - start_time) / 60)
        logger.info("---")


def main():
    """程序入口。"""
    splits = ["train", "test"]
    for split in splits:
        if split == "train":
            ct_path = "./data/synapse/Abdomen/RawData/TrainSet/img"
            seg_path = "./data/synapse/Abdomen/RawData/TrainSet/label"
            save_path = "./data/synapse/train_npz_new/"
        else:
            ct_path = "./data/synapse/Abdomen/RawData/TestSet/img"
            seg_path = "./data/synapse/Abdomen/RawData/TestSet/label"
            save_path = "./data/synapse/test_vol_h5_new/"

        upper = 275
        lower = -125

        process_split(split, ct_path, seg_path, save_path, upper, lower)


if __name__ == "__main__":
    main()
