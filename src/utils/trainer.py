"""Synapse 与 ACDC 的训练流程。"""

import logging
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from src.utils.dataset_ACDC import ACDCdataset
from src.utils.dataset_synapse import RandomGenerator, Synapse_dataset
from src.utils.utils import DiceLoss, powerset, val_single_volume


def inference(args, model, best_performance):
    """在 Synapse 测试集上进行验证。

    参数:
        参数: 训练参数。
        model: 模型。
        best_performance: 当前最佳指标。

    返回:
        平均性能指标。
    """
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
    for _, sampled_batch in tqdm(enumerate(testloader)):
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


def trainer_synapse(args, model, snapshot_path):
    """Synapse 训练流程。"""
    logging.basicConfig(
        filename=snapshot_path + "/log.txt",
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
    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id):
        """为数据加载器设置随机种子。"""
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
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = nn.DataParallel(model)

    model.to(device)
    model.train()

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)

    writer = SummaryWriter(snapshot_path + "/log")
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)
    logging.info(
        "%s iterations per epoch. %s max iterations ",
        len(trainloader),
        max_iterations,
    )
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
                print(supervision_sets)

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


def trainer_ACDC(args, model, snapshot_path):
    """ACDC 训练流程。"""
    logging.basicConfig(
        filename=snapshot_path + "/log.txt",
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
    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id):
        """为数据加载器设置随机种子。"""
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
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = nn.DataParallel(model)

    model.to(device)
    model.train()

    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)

    writer = SummaryWriter(snapshot_path + "/log")
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)
    logging.info(
        "%s iterations per epoch. %s max iterations ",
        len(trainloader),
        max_iterations,
    )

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
                print(supervision_sets)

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
            logging.info(
                "New best model saved to %s, loss=%.4f", best_path, best_loss
            )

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
