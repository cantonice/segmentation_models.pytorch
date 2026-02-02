import os
import torch
import logging
import subprocess
import sys
import json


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
    log_saver = utils.logger.LogSaver(run_dir="./logs", diy_name="test")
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
            activation="sigmoid",
        )
        utils.hooks.encoder_register_hooks(model, args.encoder_hooks)
        utils.hooks.decoder_register_hooks(model, args.decoder_hooks)
    except Exception as e:
        logger.error(f"Failed to initialize model: {e}")
        return
    
    criterion = loss.FocalLoss(mode="binary", alpha=0.75, gamma=4, ignore_index=None)  # 【待办】回头将这个写成一个通用调用的损失
    optimizer, optim_config = utils.optimizer.create_optimizer(model=model,args=args)
    scaler = torch.GradScaler("cuda") if args.amp else None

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
        verbose=True,
        amp=args.amp,
        scaler=scaler,
        )
    '''
    if args.resume:
        if os.path.isfile(args.resume):
            logger.info(f"Resuming training from checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            
            # Load model weights
            model.load_state_dict(checkpoint['model_state_dict'])
            
            # Load optimizer state
            # Note: This overwrites LR from args with the saved LR.
            # If you want to force new LR, you might need to manually update param_groups here.
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # Load scaler state
            if scaler is not None and 'scaler' in checkpoint and checkpoint['scaler'] is not None:
                scaler.load_state_dict(checkpoint['scaler'])
            
            start_epoch = checkpoint['epoch'] + 1
            best_acc = checkpoint.get('best_acc', 0.0)
            logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}. Best Acc: {best_acc:.4f}")
        else:
            logger.warning(f"Resume file found at {args.resume}, starting from scratch.")
    '''
    for epoch in range(args.epochs):

        logs = train_epoch.run(dataloader=train_dataloader)  # 当前 epoch 损失和所有评价指标的平均结果汇总表。
    
    # 保存训练完成后的终版模型到args.save_path的目录下
    os.makedirs(args.save_path, exist_ok=True)
    save_file = os.path.join(args.save_path, "final_model.pth")
    torch.save(model, save_file)
    logging.basicConfig(level=logging.INFO)
    logging.info(f"模型已保存到: {save_file}")

if __name__ == "__main__":
    main()