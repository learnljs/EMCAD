"""七、训练流程 - 使用 Trainer 类封装训练循环。

支持:
    - 训练/验证分离
    - 学习率调度
    - 早停（early stopping）
    - 实验跟踪（自动创建 experiments/exp_时间/ 目录，保存 config + best model）
"""

import logging
import os
import random
import sys
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.core.base import BaseModel
from src.utils.config import Config, TrainingConfig
from src.utils.utils import DiceLoss, powerset, val_single_volume


class Trainer:
    """训练器类，封装完整的训练流程。

    支持:
        - 训练/验证分离
        - 学习率调度
        - 早停
        - 实验跟踪（自动创建 experiments/exp_时间/ 目录）
    """

    def __init__(
        self,
        model: nn.Module,
        config: Union[Config, TrainingConfig],
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        criterion: Optional[Callable] = None,
        device: Optional[torch.device] = None,
        experiment_name: Optional[str] = None,
    ):
        """初始化训练器。

        参数:
            model: 模型
            config: 配置
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器（可选）
            optimizer: 优化器（可选）
            criterion: 损失函数（可选）
            device: 训练设备
            experiment_name: 实验名称（可选）
        """
        self.config = config if isinstance(config, TrainingConfig) else config.training
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)

        self.optimizer = optimizer or optim.AdamW(
            self.model.parameters(),
            lr=self.config.base_lr,
            weight_decay=self.config.weight_decay,
        )

        if criterion is None:
            self.criterion = self._default_criterion
        else:
            self.criterion = criterion

        self.lr_scheduler = self._setup_lr_scheduler()
        self.scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

        self.writer = None
        self.experiment_path = None
        self.experiment_name = experiment_name or f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        self.current_epoch = 0
        self.current_iteration = 0
        self.best_metric = float("-inf")

        self.early_stopping_patience = self.config.early_stopping.patience
        self.early_stopping_counter = 0
        self.early_stopping_min_delta = self.config.early_stopping.min_delta

        self.logger = logging.getLogger(__name__)

    def _default_criterion(
        self,
        outputs: Union[torch.Tensor, List[torch.Tensor]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """默认损失函数。"""
        if hasattr(self.model, "get_loss"):
            return self.model.get_loss(outputs, targets)
        else:
            w_ce = self.config.loss.w_ce
            w_dice = self.config.loss.w_dice
            num_classes = getattr(self.model, "num_classes", 2)

            ce_loss_fn = CrossEntropyLoss()
            dice_loss_fn = DiceLoss(num_classes)

            loss = 0.0
            for output in outputs if isinstance(outputs, list) else [outputs]:
                loss_ce = ce_loss_fn(output, targets.squeeze(1).long())
                loss_dice = dice_loss_fn(output, targets, softmax=True)
                loss += w_ce * loss_ce + w_dice * loss_dice
            return loss

    def _setup_lr_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """设置学习率调度器。"""
        scheduler_type = self.config.lr_scheduler.type

        if scheduler_type == "CosineAnnealingLR":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.lr_scheduler.T_max,
                eta_min=self.config.lr_scheduler.eta_min,
            )
        elif scheduler_type == "StepLR":
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1,
            )
        elif scheduler_type == "ReduceLROnPlateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="max",
                factor=0.5,
                patience=10,
            )
        else:
            return None

    def _setup_experiment(self) -> str:
        """设置实验目录。"""
        base_path = self.config.snapshot_path if hasattr(self.config, 'snapshot_path') else "./experiments/"
        self.experiment_path = os.path.join(base_path, self.experiment_name)
        os.makedirs(self.experiment_path, exist_ok=True)

        os.makedirs(os.path.join(self.experiment_path, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(self.experiment_path, "logs"), exist_ok=True)

        self.writer = SummaryWriter(os.path.join(self.experiment_path, "logs"))

        self._setup_logging()

        if isinstance(self.config, Config):
            config_path = os.path.join(self.experiment_path, "config.yaml")
            self.config.to_yaml(config_path)

        self.logger.info(f"Experiment path: {self.experiment_path}")
        return self.experiment_path

    def _setup_logging(self) -> None:
        """配置日志记录。"""
        log_file = os.path.join(self.experiment_path, "logs", "train.log")

        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        console_handler = logging.StreamHandler(sys.stdout)

        formatter = logging.Formatter(
            "[%(asctime)s.%(msecs)03d] %(message)s",
            datefmt="%H:%M:%S",
        )

        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        self.logger.setLevel(logging.INFO)

    def train(self, epochs: Optional[int] = None) -> Dict[str, Any]:
        """执行训练流程。

        参数:
            epochs: 训练轮数（覆盖配置中的值）

        返回:
            训练历史记录
        """
        if self.experiment_path is None:
            self._setup_experiment()

        max_epochs = epochs or self.config.max_epochs
        save_interval = getattr(self.config, 'save_interval', 50)
        log_interval = getattr(self.config, 'log_interval', 50)

        history = {
            "train_loss": [],
            "val_metric": [],
            "lr": [],
        }

        self.logger.info(f"Starting training for {max_epochs} epochs")
        self.logger.info(f"Training samples: {len(self.train_loader)}")

        for epoch in range(max_epochs):
            self.current_epoch = epoch

            train_loss = self._train_epoch()
            history["train_loss"].append(train_loss)

            if self.lr_scheduler is not None:
                current_lr = self.optimizer.param_groups[0]["lr"]
                history["lr"].append(current_lr)

                if isinstance(self.lr_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    if self.val_loader is not None:
                        val_metric = self._validate()
                        history["val_metric"].append(val_metric)
                        self.lr_scheduler.step(val_metric)
                else:
                    self.lr_scheduler.step()

            if self.val_loader is not None:
                val_metric = self._validate()
                history["val_metric"].append(val_metric)

                if val_metric > self.best_metric + self.early_stopping_min_delta:
                    self.best_metric = val_metric
                    self.early_stopping_counter = 0
                    self._save_checkpoint("best.pth")
                else:
                    self.early_stopping_counter += 1

                if self.early_stopping_counter >= self.early_stopping_patience:
                    self.logger.info(f"Early stopping at epoch {epoch}")
                    break

            if (epoch + 1) % save_interval == 0 or epoch == max_epochs - 1:
                self._save_checkpoint(f"epoch_{epoch}.pth")

            if (epoch + 1) % log_interval == 0:
                self.logger.info(
                    f"Epoch {epoch}/{max_epochs-1} - Loss: {train_loss:.4f}"
                )

            if self.writer is not None:
                self.writer.add_scalar("loss/train", train_loss, epoch)
                if self.val_loader is not None:
                    self.writer.add_scalar("metric/val", val_metric, epoch)

        self._save_checkpoint("last.pth")

        if self.writer is not None:
            self.writer.close()

        self.logger.info("Training finished!")
        return history

    def _train_epoch(self) -> float:
        """训练一个 epoch。"""
        self.model.train()
        total_loss = 0.0

        for batch_idx, sampled_batch in enumerate(self.train_loader):
            image_batch = sampled_batch["image"].to(self.device)
            label_batch = sampled_batch["label"].to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(image_batch, mode="train")
            if not isinstance(outputs, list):
                outputs = [outputs]

            if self.current_epoch == 0 and batch_idx == 0:
                n_outs = len(outputs)
                out_idxs = list(np.arange(n_outs))
                if self.config.supervision == "mutation":
                    supervision_sets = [x for x in powerset(out_idxs)]
                elif self.config.supervision == "deep_supervision":
                    supervision_sets = [[x] for x in out_idxs]
                else:
                    supervision_sets = [[-1]]

            loss = 0.0
            w_ce = self.config.loss.w_ce
            w_dice = self.config.loss.w_dice

            for s in supervision_sets:
                iout = 0.0
                if s == []:
                    continue
                for idx in range(len(s)):
                    iout += outputs[s[idx]]
                loss_ce = self.criterion(iout, label_batch)
                loss += w_ce * loss_ce

            for s in supervision_sets:
                iout = 0.0
                if s == []:
                    continue
                for idx in range(len(s)):
                    iout += outputs[s[idx]]
                loss_dice = self.criterion(iout, label_batch)
                loss += w_dice * loss_dice

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            self.current_iteration += 1

        return total_loss / max(len(self.train_loader), 1)

    @torch.no_grad()
    def _validate(self) -> float:
        """验证模型。"""
        self.model.eval()
        total_metric = 0.0

        for sampled_batch in self.val_loader:
            image_batch = sampled_batch["image"].to(self.device)
            label_batch = sampled_batch["label"].to(self.device)

            outputs = self.model(image_batch, mode="test")
            if isinstance(outputs, list):
                outputs = outputs[-1]

            metric_i = self._compute_metric(outputs, label_batch)
            total_metric += metric_i

        return total_metric / max(len(self.val_loader), 1)

    def _compute_metric(self, output: torch.Tensor, target: torch.Tensor) -> float:
        """计算评估指标。"""
        num_classes = getattr(self.model, "num_classes", 4)

        output_mask = output.argmax(dim=1)
        target_mask = target.squeeze(1)

        dice_scores = []
        for c in range(num_classes):
            pred_c = (output_mask == c).float()
            target_c = (target_mask == c).float()

            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()

            if union > 0:
                dice_scores.append(2.0 * intersection / union)
            else:
                dice_scores.append(1.0)

        return np.mean(dice_scores)

    def _save_checkpoint(self, filename: str) -> None:
        """保存检查点。"""
        checkpoint_dir = os.path.join(self.experiment_path, "checkpoints")
        filepath = os.path.join(checkpoint_dir, filename)

        checkpoint = {
            "epoch": self.current_epoch,
            "iteration": self.current_iteration,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_metric": self.best_metric,
        }

        if self.lr_scheduler is not None:
            checkpoint["lr_scheduler_state_dict"] = self.lr_scheduler.state_dict()

        torch.save(checkpoint, filepath)
        self.logger.info(f"Checkpoint saved: {filepath}")

    def load_checkpoint(self, filepath: str) -> None:
        """加载检查点。

        参数:
            filepath: 检查点文件路径
        """
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if "epoch" in checkpoint:
            self.current_epoch = checkpoint["epoch"] + 1
        if "iteration" in checkpoint:
            self.current_iteration = checkpoint["iteration"]
        if "best_metric" in checkpoint:
            self.best_metric = checkpoint["best_metric"]

        if self.lr_scheduler is not None and "lr_scheduler_state_dict" in checkpoint:
            self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])

        self.logger.info(f"Checkpoint loaded: {filepath}")

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """推理预测。

        参数:
            x: 输入张量

        返回:
            预测结果
        """
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            outputs = self.model(x, mode="test")
            if isinstance(outputs, list):
                outputs = outputs[-1]
            return outputs


def trainer_synapse(args, model, snapshot_path):
    """Synapse 训练流程（兼容旧接口）。"""
    from src.utils.dataset_synapse import RandomGenerator, Synapse_dataset
    from torchvision import transforms

    logging.basicConfig(
        filename=os.path.join(snapshot_path, "log.txt"),
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu

    db_train = Synapse_dataset(
        base_dir=args.root_path,
        list_dir=args.list_dir,
        split="train",
        nclass=args.num_classes,
        transform=transforms.Compose(
            [RandomGenerator(output_size=[args.img_size, args.img_size])]
        ),
    )
    logging.info("The length of train set is: %d", len(db_train))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(
        db_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.device_count() > 1 and args.n_gpu > 1:
        logging.info("Let's use %d GPUs!", torch.cuda.device_count())
        model = nn.DataParallel(model)

    model.to(device)

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)

    writer = SummaryWriter(os.path.join(snapshot_path, "log"))
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)
    logging.info("%s iterations per epoch. %s max iterations", len(trainloader), max_iterations)
    best_performance = 0.0

    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch, label_batch = (
                sampled_batch["image"],
                sampled_batch["label"],
            )
            image_batch, label_batch = (
                image_batch.cuda(),
                label_batch.squeeze(1).cuda(),
            )

            outputs = model(image_batch, mode="train")
            if not isinstance(outputs, list):
                outputs = [outputs]

            if epoch_num == 0 and i_batch == 0:
                n_outs = len(outputs)
                out_idxs = list(np.arange(n_outs))
                if args.supervision == "mutation":
                    supervision_sets = [x for x in powerset(out_idxs)]
                elif args.supervision == "deep_supervision":
                    supervision_sets = [[x] for x in out_idxs]
                else:
                    supervision_sets = [[-1]]
                logging.info("Supervision sets: %s", supervision_sets)

            loss = 0.0
            w_ce, w_dice = 0.3, 0.7
            for s in supervision_sets:
                iout = 0.0
                if s == []:
                    continue
                for idx in range(len(s)):
                    iout += outputs[s[idx]]
                loss_ce = ce_loss(iout, label_batch[:].long())
                loss_dice = dice_loss(iout, label_batch, softmax=True)
                loss += w_ce * loss_ce + w_dice * loss_dice

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            lr_ = base_lr
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_

            iter_num += 1
            writer.add_scalar("info/lr", lr_, iter_num)
            writer.add_scalar("info/total_loss", loss, iter_num)

            if iter_num % 50 == 0:
                logging.info(
                    "iteration %d, epoch %d : loss : %f, lr: %f",
                    iter_num,
                    epoch_num,
                    loss.item(),
                    lr_,
                )

        save_mode_path = os.path.join(snapshot_path, "last.pth")
        torch.save(model.state_dict(), save_mode_path)

        performance = inference(args, model, best_performance)
        save_interval = 50

        if best_performance <= performance:
            best_performance = performance
            save_mode_path = os.path.join(snapshot_path, "best.pth")
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to %s", save_mode_path)

        if (epoch_num + 1) % save_interval == 0:
            save_mode_path = os.path.join(
                snapshot_path, "epoch_" + str(epoch_num) + ".pth"
            )
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to %s", save_mode_path)

        if epoch_num >= max_epoch - 1:
            save_mode_path = os.path.join(
                snapshot_path, "epoch_" + str(epoch_num) + ".pth"
            )
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to %s", save_mode_path)

    iterator.close()
    writer.close()
    return "Training Finished!"


def inference(args, model, best_performance):
    """在 Synapse 测试集上进行验证。"""
    from src.utils.dataset_synapse import Synapse_dataset
    from torch.utils.data import DataLoader

    db_test = Synapse_dataset(
        base_dir=args.volume_path,
        split="test_vol",
        list_dir=args.list_dir,
        nclass=args.num_classes,
    )
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("%s test iterations per epoch", len(testloader))

    model.eval()
    metric_list = 0.0
    for _, sampled_batch in tqdm(enumerate(testloader), total=len(testloader)):
        image, label, case_name = (
            sampled_batch["image"],
            sampled_batch["label"],
            sampled_batch["case_name"][0],
        )
        metric_i = val_single_volume(
            image,
            label,
            model,
            classes=args.num_classes,
            patch_size=[args.img_size, args.img_size],
            case=case_name,
            z_spacing=args.z_spacing,
        )
        metric_list += np.array(metric_i)

    metric_list = metric_list / len(db_test)
    performance = np.mean(metric_list, axis=0)
    logging.info(
        "Testing performance in val model: mean_dice : %f, best_dice : %f",
        performance,
        best_performance,
    )
    return performance


def trainer_ACDC(args, model, snapshot_path):
    """ACDC 训练流程（兼容旧接口）。"""
    from src.utils.dataset_ACDC import ACDCdataset
    from torchvision import transforms

    logging.basicConfig(
        filename=os.path.join(snapshot_path, "log.txt"),
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu

    acdc_root = args.root_path.rstrip("/")
    if os.path.basename(acdc_root) == "train":
        acdc_root = os.path.dirname(acdc_root)
    logging.info("Using ACDC root dir: %s", acdc_root)

    db_train = ACDCdataset(
        base_dir=acdc_root,
        list_dir=args.list_dir,
        split="train",
        transform=transforms.Compose(
            [RandomGenerator(output_size=[args.img_size, args.img_size])]
        ),
    )
    logging.info("The length of train set is: %d", len(db_train))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(
        db_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.device_count() > 1 and args.n_gpu > 1:
        logging.info("Let's use %d GPUs!", torch.cuda.device_count())
        model = nn.DataParallel(model)

    model.to(device)

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)

    writer = SummaryWriter(os.path.join(snapshot_path, "log"))
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)
    logging.info("%s iterations per epoch. %s max iterations", len(trainloader), max_iterations)

    best_loss = 1e9
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        epoch_loss = 0.0
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch, label_batch = (
                sampled_batch["image"],
                sampled_batch["label"],
            )
            image_batch, label_batch = (
                image_batch.to(device),
                label_batch.squeeze(1).long().to(device),
            )

            outputs = model(image_batch, mode="train")
            if not isinstance(outputs, list):
                outputs = [outputs]

            if epoch_num == 0 and i_batch == 0:
                n_outs = len(outputs)
                out_idxs = list(np.arange(n_outs))
                if args.supervision == "mutation":
                    supervision_sets = [x for x in powerset(out_idxs)]
                elif args.supervision == "deep_supervision":
                    supervision_sets = [[x] for x in out_idxs]
                else:
                    supervision_sets = [[-1]]
                logging.info("Supervision sets: %s", supervision_sets)

            loss = 0.0
            w_ce, w_dice = 0.3, 0.7
            for s in supervision_sets:
                iout = 0.0
                if s == []:
                    continue
                for idx in range(len(s)):
                    iout += outputs[s[idx]]
                loss_ce = ce_loss(iout, label_batch)
                loss_dice = dice_loss(iout, label_batch, softmax=True)
                loss += w_ce * loss_ce + w_dice * loss_dice

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            lr_ = base_lr
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_

            iter_num += 1
            epoch_loss += loss.item()
            writer.add_scalar("info/lr", lr_, iter_num)
            writer.add_scalar("info/total_loss", loss, iter_num)

            if iter_num % 50 == 0:
                logging.info(
                    "iteration %d, epoch %d : loss : %f, lr: %f",
                    iter_num,
                    epoch_num,
                    loss.item(),
                    lr_,
                )

        epoch_loss /= max(len(trainloader), 1)
        logging.info(
            "[ACDC] Epoch %s finished, mean loss = %.4f",
            epoch_num,
            epoch_loss,
        )

        save_mode_path = os.path.join(snapshot_path, "last.pth")
        torch.save(model.state_dict(), save_mode_path)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_path = os.path.join(snapshot_path, "best.pth")
            torch.save(model.state_dict(), best_path)
            logging.info("New best model saved to %s, loss=%.4f", best_path, best_loss)

        save_interval = 50
        if (epoch_num + 1) % save_interval == 0 or epoch_num == max_epoch - 1:
            save_mode_path = os.path.join(
                snapshot_path, "epoch_" + str(epoch_num) + ".pth"
            )
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to %s", save_mode_path)

    iterator.close()
    writer.close()
    return "ACDC Training Finished!"
