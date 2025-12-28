"""五、配置管理 - 使用 dataclass 封装配置。

提供 from_yaml() 和 to_dict() 方法。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
import yaml


@dataclass
class DatasetConfig:
    """数据集配置。"""
    name: str = "ACDC"
    root_path: str = "/data/ACDC/train"
    volume_path: str = "/data/ACDC/test"
    list_dir: str = "/data/ACDC/lists_ACDC"
    num_classes: int = 4
    z_spacing: int = 1
    img_size: int = 224

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "name": self.name,
            "root_path": self.root_path,
            "volume_path": self.volume_path,
            "list_dir": self.list_dir,
            "num_classes": self.num_classes,
            "z_spacing": self.z_spacing,
            "img_size": self.img_size,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetConfig":
        """从字典创建。"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ModelConfig:
    """模型配置。"""
    encoder: str = "pvt_v2_b2"
    num_classes: int = 4
    kernel_sizes: List[int] = field(default_factory=lambda: [1, 3, 5])
    expansion_factor: int = 2
    dw_parallel: bool = True
    add: bool = True
    lgag_ks: int = 3
    activation: str = "relu"
    pretrain: bool = True
    pretrained_dir: str = "./model_pth/"

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "encoder": self.encoder,
            "num_classes": self.num_classes,
            "kernel_sizes": self.kernel_sizes,
            "expansion_factor": self.expansion_factor,
            "dw_parallel": self.dw_parallel,
            "add": self.add,
            "lgag_ks": self.lgag_ks,
            "activation": self.activation,
            "pretrain": self.pretrain,
            "pretrained_dir": self.pretrained_dir,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        """从字典创建。"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class LossConfig:
    """损失函数配置。"""
    w_ce: float = 0.3
    w_dice: float = 0.7

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "w_ce": self.w_ce,
            "w_dice": self.w_dice,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LossConfig":
        """从字典创建。"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class EarlyStoppingConfig:
    """早停配置。"""
    enabled: bool = False
    patience: int = 50
    min_delta: float = 0.001

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "enabled": self.enabled,
            "patience": self.patience,
            "min_delta": self.min_delta,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EarlyStoppingConfig":
        """从字典创建。"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class LRSchedulerConfig:
    """学习率调度器配置。"""
    type: str = "CosineAnnealingLR"
    T_max: int = 300
    eta_min: float = 1e-6

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "type": self.type,
            "T_max": self.T_max,
            "eta_min": self.eta_min,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LRSchedulerConfig":
        """从字典创建。"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class TrainingConfig:
    """训练配置。"""
    max_epochs: int = 300
    max_iterations: int = 50000
    batch_size: int = 6
    base_lr: float = 0.0001
    weight_decay: float = 0.0001
    seed: int = 2222
    deterministic: bool = True
    n_gpu: int = 1
    loss: LossConfig = field(default_factory=LossConfig)
    supervision: str = "mutation"
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    lr_scheduler: LRSchedulerConfig = field(default_factory=LRSchedulerConfig)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "max_epochs": self.max_epochs,
            "max_iterations": self.max_iterations,
            "batch_size": self.batch_size,
            "base_lr": self.base_lr,
            "weight_decay": self.weight_decay,
            "seed": self.seed,
            "deterministic": self.deterministic,
            "n_gpu": self.n_gpu,
            "loss": self.loss.to_dict(),
            "supervision": self.supervision,
            "early_stopping": self.early_stopping.to_dict(),
            "lr_scheduler": self.lr_scheduler.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        """从字典创建。"""
        if "loss" in data and isinstance(data["loss"], dict):
            data["loss"] = LossConfig.from_dict(data["loss"])
        if "early_stopping" in data and isinstance(data["early_stopping"], dict):
            data["early_stopping"] = EarlyStoppingConfig.from_dict(data["early_stopping"])
        if "lr_scheduler" in data and isinstance(data["lr_scheduler"], dict):
            data["lr_scheduler"] = LRSchedulerConfig.from_dict(data["lr_scheduler"])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class OutputConfig:
    """输出配置。"""
    snapshot_path: str = "./experiments/"
    save_interval: int = 50
    log_interval: int = 50

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "snapshot_path": self.snapshot_path,
            "save_interval": self.save_interval,
            "log_interval": self.log_interval,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OutputConfig":
        """从字典创建。"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class LoggingConfig:
    """日志配置。"""
    level: str = "INFO"
    format: str = "[%(asctime)s.%(msecs)03d] %(message)s"
    log_file: str = "train.log"

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "level": self.level,
            "format": self.format,
            "log_file": self.log_file,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LoggingConfig":
        """从字典创建。"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class Config:
    """项目主配置类（支持嵌套）。

    使用 dataclass 封装所有配置，提供 from_yaml() 和 to_dict() 方法。
    """
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "dataset": self.dataset.to_dict(),
            "model": self.model.to_dict(),
            "training": self.training.to_dict(),
            "output": self.output.to_dict(),
            "logging": self.logging.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        """从字典创建。"""
        config = cls()
        if "dataset" in data and isinstance(data["dataset"], dict):
            config.dataset = DatasetConfig.from_dict(data["dataset"])
        if "model" in data and isinstance(data["model"], dict):
            config.model = ModelConfig.from_dict(data["model"])
        if "training" in data and isinstance(data["training"], dict):
            config.training = TrainingConfig.from_dict(data["training"])
        if "output" in data and isinstance(data["output"], dict):
            config.output = OutputConfig.from_dict(data["output"])
        if "logging" in data and isinstance(data["logging"], dict):
            config.logging = LoggingConfig.from_dict(data["logging"])
        return config

    @classmethod
    def from_yaml(cls, filepath: str) -> "Config":
        """从 YAML 文件加载配置。

        参数:
            filepath: YAML 文件路径

        返回:
            Config 实例
        """
        with open(filepath, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data) if data else cls()

    def to_yaml(self, filepath: str) -> None:
        """保存配置到 YAML 文件。

        参数:
            filepath: YAML 文件路径
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)

    def update(self, **kwargs) -> None:
        """更新配置项。

        参数:
            kwargs: 配置更新键值对
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                current = getattr(self, key)
                if isinstance(current, (DatasetConfig, ModelConfig, TrainingConfig, OutputConfig, LoggingConfig)):
                    if isinstance(value, dict):
                        current = current.from_dict(value)
                    setattr(self, key, current)
                else:
                    setattr(self, key, value)


import os
