import logging
import os
import random
import sys
import time

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms

from utils.dataset_synapse import Synapse_dataset, RandomGenerator
from utils.dataset_ACDC import ACDCdataset
from utils.utils import powerset, one_hot_encoder, DiceLoss, val_single_volume


def inference(args, model, best_performance):
    """
    只用于 Synapse 数据集的验证（原始代码保持不动）
    """
    db_test = Synapse_dataset(
        base_dir=args.volume_path,
        split="test_vol",
        list_dir=args.list_dir,
        nclass=args.num_classes,
    )
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("{} test iterations per epoch".format(len(testloader)))

    model.eval()
    metric_list = 0.0
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        h, w = sampled_batch["image"].size()[2:]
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
        "Testing performance in val model: mean_dice : %f, best_dice : %f"
        % (performance, best_performance)
    )
    return performance


def trainer_synapse(args, model, snapshot_path):
    """
    原始 Synapse 训练代码，基本保持不动
    """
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
        "{} iterations per epoch. {} max iterations ".format(
            len(trainloader), max_iterations
        )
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

            P = model(image_batch, mode="train")
            if not isinstance(P, list):
                P = [P]

            # 第一次 forward 时确定 supervision 组合 ss
            if epoch_num == 0 and i_batch == 0:
                n_outs = len(P)
                out_idxs = list(np.arange(n_outs))
                if args.supervision == "mutation":
                    ss = [x for x in powerset(out_idxs)]
                elif args.supervision == "deep_supervision":
                    ss = [[x] for x in out_idxs]
                else:
                    ss = [[-1]]
                print(ss)

            loss = 0.0
            w_ce, w_dice = 0.3, 0.7
            for s in ss:
                iout = 0.0
                if s == []:
                    continue
                for idx in range(len(s)):
                    iout += P[s[idx]]
                loss_ce = ce_loss(iout, label_batch[:].long())
                loss_dice = dice_loss(iout, label_batch, softmax=True)
                loss += w_ce * loss_ce + w_dice * loss_dice

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 这里原代码注释掉了多项式衰减，直接用固定 lr
            lr_ = base_lr
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_

            iter_num += 1
            writer.add_scalar("info/lr", lr_, iter_num)
            writer.add_scalar("info/total_loss", loss, iter_num)

            if iter_num % 50 == 0:
                logging.info(
                    "iteration %d, epoch %d : loss : %f, lr: %f"
                    % (iter_num, epoch_num, loss.item(), lr_)
                )

        # 每个 epoch 都存 last.pth，并在 Synapse 上做一次验证
        save_mode_path = os.path.join(snapshot_path, "last.pth")
        torch.save(model.state_dict(), save_mode_path)

        performance = inference(args, model, best_performance)
        save_interval = 50

        if best_performance <= performance:
            best_performance = performance
            save_mode_path = os.path.join(snapshot_path, "best.pth")
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))

        if (epoch_num + 1) % save_interval == 0:
            save_mode_path = os.path.join(
                snapshot_path, "epoch_" + str(epoch_num) + ".pth"
            )
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))

        if epoch_num >= max_epoch - 1:
            save_mode_path = os.path.join(
                snapshot_path, "epoch_" + str(epoch_num) + ".pth"
            )
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))

    iterator.close()
    writer.close()
    return "Training Finished!"


def trainer_ACDC(args, model, snapshot_path):
    """
    新增：ACDC 数据集的训练函数

    重点改动：
    1. 使用 utils.dataset_ACDC.ACDCdataset 读取数据
    2. 自动把 /data/ACDC/train 这种 root 修正成 /data/ACDC，避免 train/train/xxx.npz
    3. 不调用原来的 inference（那个是给 Synapse 用的），只做训练和保存模型
    """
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

    # ------- 关键：修正 ACDC 根目录，避免出现 /train/train/xxx.npz -------
    # 用户一般传的是 /data/ACDC/train
    acdc_root = args.root_path.rstrip("/")
    if os.path.basename(acdc_root) == "train":
        # 例如 /data/ACDC/train -> /data/ACDC
        acdc_root = os.path.dirname(acdc_root)
    logging.info(f"Using ACDC root dir: {acdc_root}")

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
        "{} iterations per epoch. {} max iterations ".format(
            len(trainloader), max_iterations
        )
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

            P = model(image_batch, mode="train")
            if not isinstance(P, list):
                P = [P]

            if epoch_num == 0 and i_batch == 0:
                n_outs = len(P)
                out_idxs = list(np.arange(n_outs))
                if args.supervision == "mutation":
                    ss = [x for x in powerset(out_idxs)]
                elif args.supervision == "deep_supervision":
                    ss = [[x] for x in out_idxs]
                else:
                    ss = [[-1]]
                print(ss)

            loss = 0.0
            w_ce, w_dice = 0.3, 0.7
            for s in ss:
                iout = 0.0
                if s == []:
                    continue
                for idx in range(len(s)):
                    iout += P[s[idx]]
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
                    "iteration %d, epoch %d : loss : %f, lr: %f"
                    % (iter_num, epoch_num, loss.item(), lr_)
                )

        epoch_loss /= max(len(trainloader), 1)
        logging.info(
            f"[ACDC] Epoch {epoch_num} finished, mean loss = {epoch_loss:.4f}"
        )

        # 每个 epoch 都存一下 last.pth
        save_mode_path = os.path.join(snapshot_path, "last.pth")
        torch.save(model.state_dict(), save_mode_path)

        # 如果这个 epoch 的 loss 更好，就额外存 best.pth
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_path = os.path.join(snapshot_path, "best.pth")
            torch.save(model.state_dict(), best_path)
            logging.info(f"New best model saved to {best_path}, loss={best_loss:.4f}")

        # 也可以按间隔存 epoch_xxx.pth
        save_interval = 50
        if (epoch_num + 1) % save_interval == 0 or epoch_num == max_epoch - 1:
            save_mode_path = os.path.join(
                snapshot_path, "epoch_" + str(epoch_num) + ".pth"
            )
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))

    iterator.close()
    writer.close()
    return "ACDC Training Finished!"
