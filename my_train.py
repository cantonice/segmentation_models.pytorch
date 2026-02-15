import os
import torch
import logging
import subprocess
import sys
import json
import numpy


import segmentation_models_pytorch as smp
import segmentation_models_pytorch.utils as utils
import segmentation_models_pytorch.losses as loss
import segmentation_models_pytorch.datasets as datasets
import segmentation_models_pytorch.utils.metrics as metrics

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


def main():
    args = utils.config.get_args()
    # args = get_args()

    # 创建一个Logger 对象，用于记录日志
    log_saver = utils.logger.LogSaver(run_dir=args.log_dir, sub_dir=args.sub_dir)
    log_dir = log_saver.get_log_dir()
    logger = log_saver.setup_logging(log_dir)
    
    logger.info(f"Log Directory: {log_dir}")
    logger.info(f"Device: {args.device}")

    # 数据集创建
    logger.info(f"Loading dataset from {args.dataset_path}...")
    # train_datasets = datasets.PoreDataset(path=args.dataset_path, transform=None)
    train_datasets = datasets.BaseDataset(
        images_dir=os.path.join(args.dataset_path, "image"), 
        masks_dir=os.path.join(args.dataset_path, "mask"),
        size=(1536,1536),
    )
    # 数据集加载器创建
    train_dataloader = DataLoader(
        dataset=train_datasets, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=True,
        prefetch_factor=2
    )

    # 模型创建
    logger.info(f"Initializing model: {args.seg_model}")
    try:
        model = smp.create_model(
            arch=args.seg_model, 
            encoder_name=args.encoder_name, 
            encoder_weights=args.encoder_weights, 
            in_channel=3, classes=args.num_classes,
        )
        utils.hooks.encoder_register_hooks(model, args.encoder_hooks)
        utils.hooks.decoder_register_hooks(model, args.decoder_hooks)
    except Exception as e:
        logger.error(f"Failed to initialize model: {e}")
        return
    
    criterion = loss.FocalLoss(mode="binary", alpha=0.25, gamma=2, ignore_index=None)  # 【待办】回头将这个写成一个通用调用的损失
    optimizer, optim_config = utils.optimizer.create_optimizer(model=model,args=args)
    scaler = torch.GradScaler("cuda") if args.amp else None

    start_epoch = 0
    best_iou = 0.0
    # 选择是否从中断处继续训练
    if args.resume:
        torch.serialization.add_safe_globals([numpy.dtype])
        ckpt=torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device="cuda")
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to("cuda")
        start_epoch=ckpt["epoch_idx"]+1
        best_iou = ckpt["best_iou"]
        logger.info(f"Resuming from epoch {start_epoch}")

    metric=metrics.get_metric(args.metrics)
    writer = SummaryWriter(log_dir=log_dir)

    env_info = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "git_commit": utils.logger.get_git_commit_hash(),
        "cmd_args": sys.argv
    }

    full_config = {
        "args": vars(args),
        "optimizer": optim_config,
        "environment": env_info
    }
    with open(os.path.join(log_dir, "args.json"), "w") as f:
        json.dump(full_config, f, indent=4)
        logger.info("Configuration saved to args.json")

    # 实例化训练回合
    train_epoch = utils.train.TrainEpoch(
        model=model, 
        loss=criterion, 
        metrics=metric, 
        optimizer=optimizer, 
        device=args.device, 
        verbose=args.verbose,
        amp=args.amp,
        scaler=scaler,
        )

    for epoch_idx in range(start_epoch, args.epochs):
        savedir = os.path.join(log_dir, args.save_path)
        os.makedirs(savedir, exist_ok=True)
        logs = train_epoch.run(dataloader=train_dataloader)  # 当前 epoch 损失和所有评价指标的平均结果汇总表。
        log_str = f"Epoch {epoch_idx + 1} / {args.epochs}:   "
        for logs_key in ["focal_loss", "iou_score", "fscore"]:
            if logs_key in logs:
                writer.add_scalar(logs_key, logs[logs_key], global_step=epoch_idx)
            else:
                logger.info(f"Warning: {metric} not found in logs")
            log_str += f"{logs_key}:{logs[logs_key]:.4f}    "
        logger.info(log_str)

        if (epoch_idx + 1) < args.epochs:
            # 保存best.pth
            if logs["iou_score"] > best_iou:
                best_iou = logs["iou_score"]
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch_idx': epoch_idx,
                    "best_iou":best_iou
                }, os.path.join(savedir, "best.pth"))
        else:
            # 保存last.pth
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch_idx': epoch_idx,
                "best_iou":best_iou
            }, os.path.join(savedir, "last.pth"))
            logger.info(f"模型已保存到: {savedir}")

        utils.logger.log_feature_maps(writer=writer, epoch_id=epoch_idx)


if __name__ == "__main__":
    main()