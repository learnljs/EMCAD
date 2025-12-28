"""用于心脏图像分割的 ResNet 编码器主干网络。

该模块实现了多种深度的 ResNet 网络（ResNet-18/34/50/101/152），
可作为心脏图像分割模型的编码器，输出多尺度特征图用于解码器。
"""

import logging
import math

import torch.nn as nn
import torch.utils.model_zoo as model_zoo

logger = logging.getLogger(__name__)

__all__ = [
    "ResNet",
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet101",
    "resnet152",
]

model_urls = {
    "resnet18": "https://download.pytorch.org/models/resnet18-5c106cde.pth",
    "resnet34": "https://download.pytorch.org/models/resnet34-333f7ec4.pth",
    "resnet50": "https://download.pytorch.org/models/resnet50-19c8e357.pth",
    "resnet101": "https://download.pytorch.org/models/resnet101-5d3b4d8f.pth",
    "resnet152": "https://download.pytorch.org/models/resnet152-b121ed2d.pth",
}


def conv3x3(in_planes, out_planes, stride=1):
    """创建 3x3 卷积层（带边界填充）。

    用于残差块中的特征提取，保持特征图尺寸不变。

    参数:
        in_planes: 输入特征图的通道数。
        out_planes: 输出特征图的通道数。
        stride: 卷积步长，默认为 1。

    返回:
        nn.Conv2d: 配置好的 3x3 卷积层。
    """
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False
    )


class BasicBlock(nn.Module):
    """ResNet-18/34 使用的基础残差块。

    包含两个 3x3 卷积层，通过跳跃连接实现残差学习。
    适用于较浅的 ResNet 配置（如 ResNet-18/34）。
    """

    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        """初始化心脏图像分割用的基础残差块。

        参数:
            inplanes: 输入特征图的通道数。
            planes: 第一个卷积层的输出通道数。
            stride: 卷积步长，控制特征图下采样比例。
            downsample: 下采样模块，用于匹配特征图尺寸和通道数。
        """
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        """执行残差块的前向传播计算。

        参数:
            x: 输入特征图，形状为 (N, C, H, W)。

        返回:
            torch.Tensor: 输出特征图，形状为 (N, C', H', W')。
        """
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """ResNet-50/101/152 使用的瓶颈残差块。

    采用 1x1-3x3-1x3 的卷积堆叠结构，先降维再升维。
    通过瓶颈设计减少计算量，同时保持较强的特征表达能力。
    适用于较深的 ResNet 配置（如 ResNet-50/101/152）。
    """

    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        """初始化心脏图像分割用的瓶颈残差块。

        参数:
            inplanes: 输入特征图的通道数。
            planes: 瓶颈层中间卷积的输出通道数。
            stride: 卷积步长，控制特征图下采样比例。
            downsample: 下采样模块，用于匹配特征图尺寸和通道数。
        """
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(
            planes, planes * Bottleneck.expansion, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(planes * Bottleneck.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        """执行瓶颈残差块的前向传播计算。

        参数:
            x: 输入特征图，形状为 (N, C, H, W)。

        返回:
            torch.Tensor: 输出特征图，形状为 (N, C', H', W')。
        """
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    """用于心脏图像分割的 ResNet 编码器主干网络。

    支持输出多个阶段的特征图，用于心脏图像分割任务的编码器部分。
    可选择标准基础网络或深度基础网络配置。
    """

    def __init__(self, block, layers, num_classes=1000, deep_base=False, stem_width=32):
        """初始化心脏图像分割用的 ResNet 主干网络。

        参数:
            block: 残差块类型（BasicBlock 或 Bottleneck）。
            layers: 每个阶段的残差块数量列表，如 [2, 2, 2, 2] 表示 ResNet-18。
            num_classes: 分类输出的类别数（用于预训练权重加载）。
            deep_base: 是否使用深度基础网络配置。
            stem_width: 基础网络的stem宽度。
        """
        self.inplanes = stem_width * 2 if deep_base else 64

        super(ResNet, self).__init__()
        if deep_base:
            self.conv1 = nn.Sequential(
                nn.Conv2d(
                    3, stem_width, kernel_size=3, stride=2, padding=1, bias=False
                ),
                nn.BatchNorm2d(stem_width),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    stem_width, stem_width, kernel_size=3, stride=1, padding=1, bias=False
                ),
                nn.BatchNorm2d(stem_width),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    stem_width, stem_width * 2, kernel_size=3, stride=1, padding=1, bias=False
                ),
            )
        else:
            self.conv1 = nn.Conv2d(
                3, 64, kernel_size=7, stride=2, padding=3, bias=False
            )

        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AvgPool2d(7, stride=1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                n = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                module.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data.fill_(1)
                module.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        """构建一个 ResNet 阶段（包含多个残差块）。

        用于构建编码器中的不同特征提取阶段，每个阶段可能包含
        多个残差块，负责提取不同尺度的心脏图像特征。

        参数:
            block: 残差块类型。
            planes: 该阶段输出特征的通道数。
            blocks: 该阶段包含的残差块数量。
            stride: 第一个残差块的步长，控制特征图下采样。

        返回:
            nn.Sequential: 包含多个残差块的序列模块。
        """
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        """执行前向传播，返回心脏图像的多尺度特征图列表。

        依次通过 stem、layer1、layer2、layer3、layer4 处理输入心脏图像，
        返回每个阶段的输出特征用于后续的分割解码器。

        参数:
            x: 输入心脏图像张量，形状为 (N, 3, H, W)。

        返回:
            list: 包含四个阶段特征图的列表，特征图尺寸递减，通道数递增。
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        features = []
        x = self.layer1(x)
        features.append(x)
        x = self.layer2(x)
        features.append(x)
        x = self.layer3(x)
        features.append(x)
        x = self.layer4(x)
        features.append(x)

        return features


def resnet18(pretrained=False, **kwargs):
    """构建 ResNet-18 编码器（适用于心脏图像分割）。

    参数:
        pretrained: 是否加载在 ImageNet 上预训练的权重。
        **kwargs: 其他传递给 ResNet 的关键字参数。

    返回:
        ResNet: ResNet-18 模型实例。
    """
    model = ResNet(BasicBlock, [2, 2, 2, 2], **kwargs)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls["resnet18"]))
    return model


def resnet34(pretrained=False, **kwargs):
    """构建 ResNet-34 编码器（适用于心脏图像分割）。

    参数:
        pretrained: 是否加载在 ImageNet 上预训练的权重。
        **kwargs: 其他传递给 ResNet 的关键字参数。

    返回:
        ResNet: ResNet-34 模型实例。
    """
    model = ResNet(BasicBlock, [3, 4, 6, 3], **kwargs)
    if pretrained:
        logger.info("Using pretrained weight!")
        pretrained_dict = model_zoo.load_url(model_urls["resnet34"])
        logger.info("Pretrain model has been loaded!")
        model.load_state_dict(pretrained_dict)
    return model


def resnet50(pretrained=False, **kwargs):
    """构建 ResNet-50 编码器（适用于心脏图像分割）。

    参数:
        pretrained: 是否加载在 ImageNet 上预训练的权重。
        **kwargs: 其他传递给 ResNet 的关键字参数。

    返回:
        ResNet: ResNet-50 模型实例。
    """
    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    if pretrained:
        print("Using pretrained weight!")
        model.load_state_dict(model_zoo.load_url(model_urls["resnet50"]))
    return model


def resnet101(pretrained=False, **kwargs):
    """构建 ResNet-101 编码器（适用于心脏图像分割）。

    参数:
        pretrained: 是否加载在 ImageNet 上预训练的权重。
        **kwargs: 其他传递给 ResNet 的关键字参数。

    返回:
        ResNet: ResNet-101 模型实例。
    """
    model = ResNet(Bottleneck, [3, 4, 23, 3], **kwargs)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls["resnet101"]))
    return model


def resnet152(pretrained=False, **kwargs):
    """构建 ResNet-152 编码器（适用于心脏图像分割）。

    参数:
        pretrained: 是否加载在 ImageNet 上预训练的权重。
        **kwargs: 其他传递给 ResNet 的关键字参数。

    返回:
        ResNet: ResNet-152 模型实例。
    """
    model = ResNet(Bottleneck, [3, 8, 36, 3], **kwargs)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls["resnet152"]))
    return model
