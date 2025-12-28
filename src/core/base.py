"""六、模型开发规范 - 抽象基类 BaseModel。"""

from abc import ABC, abstractmethod
import os
import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional, Union


class BaseModel(nn.Module, ABC):
    """所有模型必须继承的抽象基类。

    强制实现方法:
        forward(x): 前向传播
        get_loss(outputs, targets): 计算损失

    提供通用方法:
        save(filepath): 保存模型
        load(filepath): 加载模型
        count_parameters(): 统计参数数量
        freeze_layers(layer_names): 冻结指定层
    """

    def __init__(self):
        """初始化基类。"""
        super(BaseModel, self).__init__()
        self._is_training = True

    @abstractmethod
    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        """前向传播。

        参数:
            x: 输入张量

        返回:
            模型输出
        """
        pass

    @abstractmethod
    def get_loss(
        self,
        outputs: Union[torch.Tensor, List[torch.Tensor]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """计算损失。

        参数:
            outputs: 模型输出
            targets: 目标标签

        返回:
            损失值
        """
        pass

    def save(self, filepath: str, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
        """保存模型到文件。

        参数:
            filepath: 保存路径
            optimizer: 优化器（可选，保存训练状态）
        """
        checkpoint = {
            "model_state_dict": self.state_dict(),
        }
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(checkpoint, filepath)

    def load(self, filepath: str, device: torch.device = None) -> None:
        """从文件加载模型。

        参数:
            filepath: 模型文件路径
            device: 加载设备
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")

        checkpoint = torch.load(filepath, map_location=device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.load_state_dict(checkpoint)

    def count_parameters(self, trainable: bool = True) -> int:
        """统计模型参数量。

        参数:
            trainable: 只统计可训练参数

        返回:
            参数数量
        """
        if trainable:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def get_parameter_groups(self) -> Dict[str, int]:
        """获取参数分组统计。

        返回:
            参数字典（层名: 参数量）
        """
        groups = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                if param.dim() == 4:
                    layer_type = "conv"
                elif param.dim() == 1:
                    layer_type = "norm"
                elif param.dim() == 2:
                    layer_type = "linear"
                else:
                    layer_type = "other"

                groups[f"{layer_type}_{name.split('.')[0]}"] = (
                    groups.get(f"{layer_type}_{name.split('.')[0]}", 0) + param.numel()
                )
        return groups

    def freeze_layers(self, layer_names: List[str]) -> None:
        """冻结指定名称的层。

        参数:
            layer_names: 要冻结的层名称列表
        """
        for name, param in self.named_parameters():
            for layer_name in layer_names:
                if layer_name in name:
                    param.requires_grad = False

    def unfreeze_layers(self, layer_names: List[str]) -> None:
        """解冻指定名称的层。

        参数:
            layer_names: 要解冻的层名称列表
        """
        for name, param in self.named_parameters():
            for layer_name in layer_names:
                if layer_name in name:
                    param.requires_grad = True

    def get_gradients(self) -> Dict[str, torch.Tensor]:
        """获取所有可训练参数的梯度。

        返回:
            梯度字典
        """
        gradients = {}
        for name, param in self.named_parameters():
            if param.requires_grad and param.grad is not None:
                gradients[name] = param.grad
        return gradients

    def set_train_mode(self, mode: bool = True) -> None:
        """设置训练/评估模式。

        参数:
            mode: True 为训练模式，False 为评估模式
        """
        self._is_training = mode
        self.train(mode)

    def get_info(self) -> Dict[str, Any]:
        """获取模型信息。

        返回:
            模型信息字典
        """
        return {
            "model_name": self.__class__.__name__,
            "total_parameters": self.count_parameters(trainable=False),
            "trainable_parameters": self.count_parameters(trainable=True),
            "layers": len(list(self.modules())),
        }
