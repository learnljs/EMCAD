"""EMCADNet 网络定义。"""

import logging
from typing import List, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.base import BaseModel
from src.core.decoders import EMCAD
from src.core.pvtv2 import pvt_v2_b0, pvt_v2_b1, pvt_v2_b2, pvt_v2_b3, pvt_v2_b4, pvt_v2_b5
from src.core.resnet import resnet18, resnet34, resnet50, resnet101, resnet152
from src.utils.utils import DiceLoss


class EMCADNet(BaseModel):
    """EMCAD 端到端网络封装。

    继承自 BaseModel，实现了必须的方法：
        forward(x): 前向传播
        get_loss(outputs, targets): 计算损失

    同时继承了 BaseModel 提供的通用方法：
        save(filepath), load(filepath), count_parameters(), freeze_layers(layer_names)
    """

    def __init__(
        self,
        num_classes=1,
        kernel_sizes=None,
        expansion_factor=2,
        dw_parallel=True,
        add=True,
        lgag_ks=3,
        activation="relu",
        encoder="pvt_v2_b2",
        pretrain=True,
        pretrained_dir="./pretrained_pth/pvt/",
    ):
        """初始化网络。"""
        super(EMCADNet, self).__init__()
        if kernel_sizes is None:
            kernel_sizes = [1, 3, 5]

        self.num_classes = num_classes
        self.encoder = encoder
        self.pretrain = pretrain

        self.conv = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=1),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True),
        )

        if encoder == "pvt_v2_b0":
            self.backbone = pvt_v2_b0()
            path = pretrained_dir + "/pvt_v2_b0.pth"
            channels = [256, 160, 64, 32]
        elif encoder == "pvt_v2_b1":
            self.backbone = pvt_v2_b1()
            path = pretrained_dir + "/pvt_v2_b1.pth"
            channels = [512, 320, 128, 64]
        elif encoder == "pvt_v2_b2":
            self.backbone = pvt_v2_b2()
            path = pretrained_dir + "/pvt_v2_b2.pth"
            channels = [512, 320, 128, 64]
        elif encoder == "pvt_v2_b3":
            self.backbone = pvt_v2_b3()
            path = pretrained_dir + "/pvt_v2_b3.pth"
            channels = [512, 320, 128, 64]
        elif encoder == "pvt_v2_b4":
            self.backbone = pvt_v2_b4()
            path = pretrained_dir + "/pvt_v2_b4.pth"
            channels = [512, 320, 128, 64]
        elif encoder == "pvt_v2_b5":
            self.backbone = pvt_v2_b5()
            path = pretrained_dir + "/pvt_v2_b5.pth"
            channels = [512, 320, 128, 64]
        elif encoder == "resnet18":
            self.backbone = resnet18(pretrained=pretrain)
            channels = [512, 256, 128, 64]
        elif encoder == "resnet34":
            self.backbone = resnet34(pretrained=pretrain)
            channels = [512, 256, 128, 64]
        elif encoder == "resnet50":
            self.backbone = resnet50(pretrained=pretrain)
            channels = [2048, 1024, 512, 256]
        elif encoder == "resnet101":
            self.backbone = resnet101(pretrained=pretrain)
            channels = [2048, 1024, 512, 256]
        elif encoder == "resnet152":
            self.backbone = resnet152(pretrained=pretrain)
            channels = [2048, 1024, 512, 256]
        else:
            logging.warning(
                "Encoder not implemented! Continuing with default encoder pvt_v2_b2."
            )
            self.backbone = pvt_v2_b2()
            path = pretrained_dir + "/pvt_v2_b2.pth"
            channels = [512, 320, 128, 64]

        if pretrain and "pvt_v2" in encoder:
            save_model = torch.load(path)
            model_dict = self.backbone.state_dict()
            state_dict = {k: v for k, v in save_model.items() if k in model_dict}
            model_dict.update(state_dict)
            self.backbone.load_state_dict(model_dict)

        logging.info(
            "Model %s created, param count: %d",
            encoder + " backbone: ", sum(m.numel() for m in self.backbone.parameters())
        )

        self.decoder = EMCAD(
            channels=channels,
            kernel_sizes=kernel_sizes,
            expansion_factor=expansion_factor,
            dw_parallel=dw_parallel,
            add=add,
            lgag_ks=lgag_ks,
            activation=activation,
        )

        logging.info(
            "Model %s created, param count: %d",
            "EMCAD decoder: ", sum(m.numel() for m in self.decoder.parameters())
        )

        self.out_head4 = nn.Conv2d(channels[0], num_classes, 1)
        self.out_head3 = nn.Conv2d(channels[1], num_classes, 1)
        self.out_head2 = nn.Conv2d(channels[2], num_classes, 1)
        self.out_head1 = nn.Conv2d(channels[3], num_classes, 1)

    def forward(self, x: torch.Tensor, mode: str = "test") -> List[torch.Tensor]:
        """前向计算。

        参数:
            x: 输入张量
            mode: 模式 ('train' 或 'test')

        返回:
            输出张量列表 [p4, p3, p2, p1]
        """
        if x.size()[1] == 1:
            x = self.conv(x)

        x1, x2, x3, x4 = self.backbone(x)

        dec_outs = self.decoder(x4, [x3, x2, x1])

        p4 = self.out_head4(dec_outs[0])
        p3 = self.out_head3(dec_outs[1])
        p2 = self.out_head2(dec_outs[2])
        p1 = self.out_head1(dec_outs[3])

        p4 = F.interpolate(p4, scale_factor=32, mode="bilinear")
        p3 = F.interpolate(p3, scale_factor=16, mode="bilinear")
        p2 = F.interpolate(p2, scale_factor=8, mode="bilinear")
        p1 = F.interpolate(p1, scale_factor=4, mode="bilinear")

        return [p4, p3, p2, p1]

    def get_loss(
        self,
        outputs: List[torch.Tensor],
        targets: torch.Tensor,
        w_ce: float = 0.3,
        w_dice: float = 0.7,
    ) -> torch.Tensor:
        """计算损失。

        参数:
            outputs: 模型输出列表
            targets: 目标标签
            w_ce: 交叉熵损失权重
            w_dice: Dice 损失权重

        返回:
            总损失值
        """
        from torch.nn.modules.loss import CrossEntropyLoss

        ce_loss_fn = CrossEntropyLoss()
        dice_loss_fn = DiceLoss(self.num_classes)

        loss = 0.0
        for output in outputs:
            loss_ce = ce_loss_fn(output, targets.squeeze(1).long())
            loss_dice = dice_loss_fn(output, targets, softmax=True)
            loss += w_ce * loss_ce + w_dice * loss_dice

        return loss


if __name__ == "__main__":
    logger.info("Testing EMCADNet forward pass")
    model = EMCADNet().cuda()
    input_tensor = torch.randn(1, 3, 352, 352).cuda()

    outputs = model(input_tensor)
    logger.info("Output sizes: %s, %s, %s, %s",
        outputs[0].size(), outputs[1].size(), outputs[2].size(), outputs[3].size())
