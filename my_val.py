import os
import torch
import logging
import argparse

import segmentation_models_pytorch as smp
import segmentation_models_pytorch.utils as utils
import segmentation_models_pytorch.losses as loss
import segmentation_models_pytorch.datasets as datasets
import segmentation_models_pytorch.utils.metrics as metrics

from torch.utils.data import DataLoader

def get_args():
    parser = argparse.ArgumentParser(description="image segmentation validation script parameter parser")
    parser.add_argument("--dataset_path", type=str, default="/root/autodl-tmp/datasets/casting/train_dataset",
                        help="验证集路径，需有image和mask两个子文件夹")
    parser.add_argument("--num_classes", type=int, default=1, help="类别数")
    parser.add_argument("--in_channel", type=int, default=1, help="输入通道数")
    parser.add_argument("--seg_model", type=str, default="Unet", help="分割模型架构")
    parser.add_argument("--encoder_name", type=str, default="resnet34", help="编码器主干网络")
    parser.add_argument("--encoder_weights", type=str, default=None, help="编码器预训练权重")
    parser.add_argument("--batch_size", type=int, default=8, help="batch size")
    parser.add_argument("--num_workers", type=int, default=8, help="数据装载器子进程数")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="设备")
    parser.add_argument("--metrics", nargs="+", choices=["iou_score", "f1_score"], default=["iou_score", "f1_score"], help="评价指标")
    parser.add_argument("--model_path", type=str, required=True, default="/root/autodl-tmp/code/segmentation_models.pytorch/test/final_model.pth", help="待验证模型路径")
    parser.add_argument("--log_path", type=str, default="./val_log.txt", help="验证日志保存路径")
    return parser.parse_args()

def main():
    args = get_args()
    # 数据集
    val_datasets = datasets.PoreDataset(path=args.dataset_path, transform=None)
    val_dataloader = DataLoader(
        dataset=val_datasets,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=True,
        prefetch_factor=2
    )

    # 加载模型
    model = torch.load(args.model_path, map_location=args.device, weights_only=False)
    model.to(args.device)

    # 损失函数（可选，验证时一般只用指标）
    criterion = loss.FocalLoss(mode="binary", alpha=0.75, gamma=4, ignore_index=None)
    metric = metrics.get_metric(args.metrics)

    # 实例化验证回合
    valid_epoch = utils.train.ValidEpoch(
        model=model,
        loss=criterion,
        metrics=metric,
        device=args.device,
        verbose=True
    )

    logs = valid_epoch.run(dataloader=val_dataloader)

    # 保存日志
    with open(args.log_path, "w") as f:
        for k, v in logs.items():
            f.write(f"{k}: {v:.4f}\n")
    logging.basicConfig(level=logging.INFO)
    logging.info(f"验证日志已保存到: {args.log_path}")

if __name__ == "__main__":
    main()