"""训练、评估与可视化相关的工具函数。"""

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
from medpy import metric
from ptflops import get_model_complexity_info
from scipy.ndimage import zoom
from segmentation_mask_overlay import overlay_masks
from thop import clever_format
from thop import profile


def powerset(seq):
    """生成序列的所有子集。

    参数:
        seq: 输入序列。

    生成:
        输入序列的所有子集。
    """
    if len(seq) <= 1:
        yield seq
        yield []
    else:
        for item in powerset(seq[1:]):
            yield [seq[0]] + item
            yield item


def clip_gradient(optimizer, grad_clip):
    """对优化器内参数梯度进行截断。

    参数:
        optimizer: 待处理的优化器。
        grad_clip: 梯度绝对值上限。

    返回:
        None。
    """
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def adjust_lr(optimizer, init_lr, epoch, decay_rate=0.1, decay_epoch=30):
    """按 epoch 进行阶梯式学习率衰减。

    参数:
        optimizer: 待更新的优化器。
        init_lr: 初始学习率（保留以兼容接口）。
        epoch: 当前 epoch。
        decay_rate: 衰减倍率。
        decay_epoch: 衰减间隔。

    返回:
        None。
    """
    decay = decay_rate ** (epoch // decay_epoch)
    for param_group in optimizer.param_groups:
        param_group["lr"] *= decay


class AvgMeter(object):
    """用于记录滑动平均的计量器。"""

    def __init__(self, num=40):
        """初始化计量器。

        参数:
            num: 统计窗口长度。
        """
        self.num = num
        self.reset()

    def reset(self):
        """重置统计信息。"""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.losses = []

    def update(self, val, n=1):
        """更新计量器。

        参数:
            val: 新的数值。
            n: 权重系数。
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.losses.append(val)

    def show(self):
        """返回最近窗口的均值。

        返回:
            张量形式的均值。
        """
        start = np.maximum(len(self.losses) - self.num, 0)
        return torch.mean(torch.stack(self.losses[start:]))


def CalParams(model, input_tensor):
    """使用 THOP 统计 FLOPs 与参数量。

    参数:
        model: 待统计的模型。
        input_tensor: 示例输入。

    返回:
        None。
    """
    flops, params = profile(model, inputs=(input_tensor,))
    flops, params = clever_format([flops, params], "%.3f")
    print("[Statistics Information]\nFLOPs: {}\nParams: {}".format(
        flops, params
    ))


def one_hot_encoder(input_tensor, dataset, n_classes=None):
    """将标签张量进行 one-hot 编码。

    参数:
        input_tensor: 标签张量。
        dataset: 数据集名称。
        n_classes: 类别数。

    返回:
        one-hot 编码后的张量。
    """
    tensor_list = []
    if dataset == "MMWHS":
        label_values = [0, 205, 420, 500, 550, 600, 820, 850]
        for value in label_values:
            temp_prob = input_tensor == value
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()
    for i in range(n_classes):
        temp_prob = input_tensor == i
        tensor_list.append(temp_prob.unsqueeze(1))
    output_tensor = torch.cat(tensor_list, dim=1)
    return output_tensor.float()


class DiceLoss(nn.Module):
    """多分类分割的 Dice 损失。"""

    def __init__(self, n_classes):
        """初始化 Dice 损失。

        参数:
            n_classes: 类别数。
        """
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        """对标签进行 one-hot 编码。"""
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        """计算单类 Dice 损失。"""
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        return 1 - loss

    def forward(self, inputs, target, weight=None, softmax=False):
        """计算多类 Dice 损失。

        参数:
            inputs: 模型输出。
            target: 标签。
            weight: 类别权重。
            softmax: 是否对输入做 softmax。

        返回:
            标量损失值。

        异常:
            AssertionError: 输入与标签形状不一致时抛出。
        """
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), (
            "predict {} & target {} shape do not match".format(
                inputs.size(), target.size()
            )
        )
        loss = 0.0
        for i in range(self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            loss += dice * weight[i]
        return loss / self.n_classes


def calculate_metric_percase(pred, gt):
    """计算单个样本的多种评价指标。"""
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        jaccard = metric.binary.jc(pred, gt)
        asd = metric.binary.assd(pred, gt)
        return dice, hd95, jaccard, asd
    if pred.sum() > 0 and gt.sum() == 0:
        return 1, 0, 1, 0
    return 0, 0, 0, 0


def calculate_dice_percase(pred, gt):
    """计算单个样本的 Dice 分数。"""
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum() > 0:
        return metric.binary.dc(pred, gt)
    if pred.sum() > 0 and gt.sum() == 0:
        return 1
    return 0


def test_single_volume(
    image,
    label,
    net,
    classes,
    patch_size=None,
    test_save_path=None,
    case=None,
    z_spacing=1,
    class_names=None,
):
    """对单个体数据进行推理并可选保存结果。

    参数:
        image: 输入影像张量。
        label: 标签张量。
        net: 分割模型。
        classes: 类别数。
        patch_size: 目标切片尺寸。
        test_save_path: 输出目录。
        case: 样本名称。
        z_spacing: Z 轴间距。
        class_names: 类别名称列表。

    返回:
        每类的指标列表。
    """
    if patch_size is None:
        patch_size = [256, 256]
    image = image.squeeze(0).cpu().detach().numpy()
    label = label.squeeze(0).cpu().detach().numpy()
    if class_names is None:
        mask_labels = np.arange(1, classes)
    else:
        mask_labels = class_names
    cmaps = mcolors.CSS4_COLORS
    my_colors = [
        "red",
        "darkorange",
        "yellow",
        "forestgreen",
        "blue",
        "purple",
        "magenta",
        "cyan",
        "deeppink",
        "chocolate",
        "olive",
        "deepskyblue",
        "darkviolet",
    ]
    cmap = {
        key: cmaps[key]
        for key in sorted(cmaps.keys())
        if key in my_colors[: classes - 1]
    }
    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice_arr = image[ind, :, :]
            x, y = slice_arr.shape[0], slice_arr.shape[1]
            if x != patch_size[0] or y != patch_size[1]:
                slice_arr = zoom(
                    slice_arr,
                    (patch_size[0] / x, patch_size[1] / y),
                    order=3,
                )
            input_tensor = (
                torch.from_numpy(slice_arr)
                .unsqueeze(0)
                .unsqueeze(0)
                .float()
                .cuda()
            )
            net.eval()
            with torch.no_grad():
                outputs = net(input_tensor)[-1]
                out = torch.argmax(
                    torch.softmax(outputs, dim=1), dim=1
                ).squeeze(0)
                out = out.cpu().detach().numpy()
                if x != patch_size[0] or y != patch_size[1]:
                    pred = zoom(
                        out,
                        (x / patch_size[0], y / patch_size[1]),
                        order=0,
                    )
                else:
                    pred = out
                prediction[ind] = pred

                lbl = label[ind, :, :]
                masks = [lbl == i for i in range(1, classes)]
                preds_o = [pred == i for i in range(1, classes)]

                fig_gt = overlay_masks(
                    image[ind, :, :],
                    masks,
                    labels=mask_labels,
                    colors=cmap,
                    mask_alpha=0.5,
                )
                fig_pred = overlay_masks(
                    image[ind, :, :],
                    preds_o,
                    labels=mask_labels,
                    colors=cmap,
                    mask_alpha=0.5,
                )
                fig_gt.savefig(
                    test_save_path + "/" + case + "_" + str(ind) + "_gt.png",
                    bbox_inches="tight",
                    dpi=300,
                )
                fig_pred.savefig(
                    test_save_path
                    + "/"
                    + case
                    + "_"
                    + str(ind)
                    + "_pred.png",
                    bbox_inches="tight",
                    dpi=300,
                )
    else:
        input_tensor = (
            torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().cuda()
        )
        net.eval()
        with torch.no_grad():
            outputs = net(input_tensor)[-1]
            out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))

    if test_save_path is not None:
        img_itk = sitk.GetImageFromArray(image.astype(np.float32))
        prd_itk = sitk.GetImageFromArray(prediction.astype(np.float32))
        lab_itk = sitk.GetImageFromArray(label.astype(np.float32))
        img_itk.SetSpacing((1, 1, z_spacing))
        prd_itk.SetSpacing((1, 1, z_spacing))
        lab_itk.SetSpacing((1, 1, z_spacing))
        sitk.WriteImage(prd_itk, test_save_path + "/" + case + "_pred.nii.gz")
        sitk.WriteImage(img_itk, test_save_path + "/" + case + "_img.nii.gz")
        sitk.WriteImage(lab_itk, test_save_path + "/" + case + "_gt.nii.gz")
    return metric_list


def val_single_volume(
    image,
    label,
    net,
    classes,
    patch_size=None,
    test_save_path=None,
    case=None,
    z_spacing=1,
):
    """对单个体数据进行验证推理。"""
    if patch_size is None:
        patch_size = [256, 256]
    image = image.squeeze(0).cpu().detach().numpy()
    label = label.squeeze(0).cpu().detach().numpy()

    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice_arr = image[ind, :, :]
            x, y = slice_arr.shape[0], slice_arr.shape[1]
            if x != patch_size[0] or y != patch_size[1]:
                slice_arr = zoom(
                    slice_arr,
                    (patch_size[0] / x, patch_size[1] / y),
                    order=3,
                )
            input_tensor = (
                torch.from_numpy(slice_arr)
                .unsqueeze(0)
                .unsqueeze(0)
                .float()
                .cuda()
            )
            net.eval()
            with torch.no_grad():
                outputs = net(input_tensor)[-1]
                out = torch.argmax(
                    torch.softmax(outputs, dim=1), dim=1
                ).squeeze(0)
                out = out.cpu().detach().numpy()
                if x != patch_size[0] or y != patch_size[1]:
                    pred = zoom(
                        out,
                        (x / patch_size[0], y / patch_size[1]),
                        order=0,
                    )
                else:
                    pred = out
                prediction[ind] = pred
    else:
        input_tensor = (
            torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().cuda()
        )
        net.eval()
        with torch.no_grad():
            outputs = net(input_tensor)[-1]
            out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_dice_percase(prediction == i, label == i))
    return metric_list


def horizontal_flip(image):
    """水平翻转 numpy 图像。"""
    return image[:, ::-1, :]


def vertical_flip(image):
    """垂直翻转 numpy 图像。"""
    return image[::-1, :, :]


def tta_model(model, image):
    """使用翻转进行测试时增强。"""
    n_image = image
    h_image = horizontal_flip(image)
    v_image = vertical_flip(image)

    n_mask = model.predict(np.expand_dims(n_image, axis=0))[0]
    h_mask = model.predict(np.expand_dims(h_image, axis=0))[0]
    v_mask = model.predict(np.expand_dims(v_image, axis=0))[0]

    h_mask = horizontal_flip(h_mask)
    v_mask = vertical_flip(v_mask)

    return (n_mask + h_mask + v_mask) / 3.0


def cal_params_flops(model, size, logger):
    """记录模型 FLOPs 与参数量信息。"""
    input_tensor = torch.randn(1, 3, size, size).cuda()
    flops, params = profile(model, inputs=(input_tensor,))
    print("flops", flops / 1e9)  # 打印计算量
    print("params", params / 1e6)  # 打印参数量

    total = sum(p.numel() for p in model.parameters())
    print("Total params: %.2fM" % (total / 1e6))
    logger.info(
        "flops: %s, params: %s, Total params: : %.4f",
        flops / 1e9,
        params / 1e6,
        total / 1e6,
    )


def print_model_stats(model, input_size=(3, 224, 224)):
    """打印模型的 GMACs 与参数量。"""
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model created, param count: {total_params}")

    macs, params = get_model_complexity_info(
        model, input_size, as_strings=True, print_per_layer_stat=True
    )
    print(f"Model: {macs} GMACs, {params} parameters")
