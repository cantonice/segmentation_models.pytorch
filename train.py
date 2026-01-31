import torch
import os
import logging
import datetime
import argparse
import json
import torchvision.utils as vutils
from tqdm import tqdm
import segmentation_models_pytorch as smp
import segmentation_models_pytorch.datasets as datasets
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import subprocess
import sys
from segmentation_models_pytorch.utils import hooks
import numpy as np
from segmentation_models_pytorch.utils.metrics import IoU, Fscore
import segmentation_models_pytorch.utils as utils
import segmentation_models_pytorch.losses as losses
# Try importing albumentations for data augmentation
try:
    import albumentations as A
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_git_commit_hash():
    """Returns the current git commit hash if available."""
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL).strip().decode('utf-8')
    except:
        return "Unknown (Git not found or not a repo)"

def get_args():
    parser = argparse.ArgumentParser(description="Image Segmentation Training Script with Enhanced Features")
    
    # ---------------------------
    # 1. Dataset & Paths
    # ---------------------------
    parser.add_argument("--dataset_path", type=str, default="/root/autodl-tmp/datasets/jiayilian", 
                        help="Path to the dataset directory (must contain 'image' and 'mask' subfolders).")
    # 注意：不再使用 save_path 指定具体的权重目录，而是统一到 log_dir/run_name 下
    parser.add_argument("--save_path", type=str, default=None, 
                        help="[Deprecated] Use run_dir logic instead. Kept for backward compatibility.")
    parser.add_argument("--log_dir", type=str, default=os.path.join(SCRIPT_DIR, "logs"), 
                        help="Base directory to create experiment folders.")
    parser.add_argument("--exp_name", type=str, default=None, 
                        help="Experiment name. Will always be suffixed with a timestamp. Default is '{encoder_name}_{timestamp}'.")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to a checkpoint (.pth) to resume training from.")

    # ---------------------------
    # 2. Model Parameters
    # ---------------------------
    parser.add_argument("--encoder_name", type=str, default="resnet34", 
                        help="Name of the encoder backbone (e.g., resnet34, resnet50, efficianet-b0).")
    parser.add_argument("--encoder_weights", type=str, default="imagenet", 
                        help="Pretrained weights for the encoder (e.g., 'imagenet').")
    parser.add_argument("--classes", type=int, default=2, 
                        help="Number of output classes (including background).")
    
    # ---------------------------
    # 3. Training Hyperparameters
    # ---------------------------
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for training.")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of subprocesses for data loading.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", 
                        help="Device to use for training ('cuda' or 'cpu').")

    # ---------------------------
    # 4. Optimizer Parameters (New)
    # ---------------------------
    parser.add_argument("--optim", type=str, default="adamw", choices=['sgd', 'adam', 'adamw'],
                        help="Optimizer to use: 'sgd', 'adam', 'adamw'. Default: sgd")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    # SGD specific
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum for SGD.")
    parser.add_argument("--nesterov", action="store_true", help="Enable Nesterov momentum for SGD.")
    # Common / Adam specific
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay (L2 penalty).")
    # Adam/AdamW specific (using simple args for commonly tuned ones)
    # betas usually default to (0.9, 0.999), eps to 1e-8. Can add if strictly needed.

    # ---------------------------
    # 5. Advanced Options
    # ---------------------------
    parser.add_argument("--amp", action="store_true", 
                        help="Enable Automatic Mixed Precision (AMP) for faster training and lower memory usage.")
    parser.add_argument("--augment", action="store_true", 
                        help="Enable data augmentation using Albumentations (Flip, Rotate, etc.).")

    # ---------------------------
    # 6. Visualization Hooks
    # ---------------------------
    parser.add_argument("--encoder_hooks", nargs="+", type=str, default=["layer1"], 
                        help="List of encoder layer names to hook for feature map visualization (e.g., layer1).")
    parser.add_argument("--decoder_hooks", nargs="+", type=str, default=["layer1"], 
                        help="List of decoder layer names to hook for feature map visualization.")
    
    return parser.parse_args()

def setup_logging(run_dir):
    """Configures logging to both file (in run_dir) and console."""
    os.makedirs(run_dir, exist_ok=True)
    
    # Clear any existing handlers to avoid duplicates
    root_logger = logging.getLogger()
    if root_logger.handlers:
        root_logger.handlers = []

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(run_dir, "train.log")),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

class AugmentationWrapper:
    """Wraps Albumentations transforms to be compatible with a dataset that calls transform(image, mask)."""
    def __init__(self, transform):
        self.transform = transform
        
    def __call__(self, image, mask):
        return self.transform(image=image, mask=mask)

def get_training_augmentation():
    """Defines the training augmentation pipeline."""
    if not ALBUMENTATIONS_AVAILABLE:
        return None
    train_transform = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        # Add more augmentations here...
    ]
    return A.Compose(train_transform)

def get_dataloader(dataset_path, batch_size, num_workers, augment=False):
    """Initializes and returns the DataLoader with optional augmentation."""
    logger = logging.getLogger(__name__)
    
    transform = None
    if augment:
        if ALBUMENTATIONS_AVAILABLE:
            aug_pipeline = get_training_augmentation()
            transform = AugmentationWrapper(aug_pipeline)
            logger.info("Data Augmentation Enabled (Albumentations).")
        else:
            logger.warning("Data Augmentation was requested but 'albumentations' is not installed. Training will proceed without augmentation.")

    try:
        train_dataset = datasets.PoreDataset(dataset_path, transform=transform) 
        train_dataloader = DataLoader(
            dataset=train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=num_workers,
            pin_memory=True if torch.cuda.is_available() else False,
            persistent_workers=True,
            prefetch_factor=2
        )
        return train_dataloader
    except AttributeError:
        logger.error("datasets.PoreDataset not found. Please ensure segmentation_models_pytorch.datasets has PoreDataset.")
        raise
    except Exception as e:
        logger.error(f"Error initializing dataloader: {e}")
        raise

def log_feature_maps(writer, epoch):
    """Logs captured feature maps to TensorBoard."""
    for name, act in hooks.activation.items():
        feature_maps = act[0] # Take first image in batch
        num_channels = feature_maps.size(0)
        display_channels = min(num_channels, 16)
        features_to_show = feature_maps[:display_channels].unsqueeze(1)
        
        # Normalize 0-1
        min_v = features_to_show.min(dim=2, keepdim=True)[0].min(dim=3, keepdim=True)[0]
        max_v = features_to_show.max(dim=2, keepdim=True)[0].max(dim=3, keepdim=True)[0]
        features_to_show = (features_to_show - min_v) / (max_v - min_v + 1e-8)
        
        grid = vutils.make_grid(features_to_show, nrow=4, padding=2, normalize=False)
        writer.add_image(f"FeatureMaps/{name}", grid, global_step=epoch)

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, total_epochs, writer=None, scaler=None):
    model.train() 
    model.to(device)
    
    total_loss = 0.0
    total_correct = 0
    total_pixels = 0

    # 初始化IoU和Fscore
    iou_metric = IoU(threshold=0.5)
    dice_metric = Fscore(beta=1, threshold=0.5)

    total_iou = 0.0
    total_dice = 0.0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{total_epochs}", leave=True, ncols=120)
    for i, (images, masks) in enumerate(pbar):
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()

        with torch.autocast("cuda",enabled=(scaler is not None)):
            outputs = model(images)  
            loss = criterion(outputs, masks)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        preds = torch.argmax(outputs, dim=1)
        correct = (preds == masks).sum().item()
        
        # 计算IoU和Dice
        batch_iou = iou_metric(preds, masks)
        batch_dice = dice_metric(preds, masks)
        total_iou += batch_iou.item()
        total_dice += batch_dice.item()

        total_correct += correct
        total_pixels += masks.numel()
        total_loss += loss.item()
        
        # Log visualization (only first batch)
        if writer is not None and i == 0:
            writer.add_images('Input/Images', images, global_step=epoch)
            writer.add_images('Input/GroundTruth', masks.unsqueeze(1).float(), global_step=epoch)
            writer.add_images('Output/Prediction', preds.unsqueeze(1).float(), global_step=epoch)
            log_feature_maps(writer, epoch)

        running_loss = total_loss / (i + 1)
        running_acc = total_correct / total_pixels if total_pixels > 0 else 0.0
        running_iou = total_iou / (i + 1)
        running_dice = total_dice / (i + 1)
        
        pbar.set_postfix({
            "Loss": f"{running_loss:.4f}", 
            "Acc": f"{running_acc:.4f}",
            "IoU": f"{running_iou:.4f}",
            "Dice": f"{running_dice:.4f}",
            "Lr": f"{optimizer.param_groups[0]['lr']:.6f}"
        })

    epoch_loss = total_loss / len(dataloader)
    pixel_acc = total_correct / total_pixels if total_pixels > 0 else 0.0
    epoch_iou = total_iou / len(dataloader)
    epoch_dice = total_dice / len(dataloader)

    return epoch_loss, pixel_acc, epoch_iou, epoch_dice

def create_optimizer(model, args):
    """Creates the optimizer based on arguments."""
    optim_name = args.optim.lower()
    if optim_name == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(), 
            lr=args.lr, 
            momentum=args.momentum, 
            weight_decay=args.weight_decay,
            nesterov=args.nesterov
        )
        optim_params = {
            "name": "SGD",
            "lr": args.lr,
            "momentum": args.momentum,
            "weight_decay": args.weight_decay,
            "nesterov": args.nesterov
        }
    elif optim_name == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        optim_params = {
            "name": "Adam",
            "lr": args.lr,
            "weight_decay": args.weight_decay
        }
    elif optim_name == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        optim_params = {
            "name": "AdamW",
            "lr": args.lr,
            "weight_decay": args.weight_decay
        }
    else:
        raise ValueError(f"Unsupported optimizer: {optim_name}")
    
    return optimizer, optim_params

def main():
    args = get_args()
    
    # ---------------------------
    # 1. Setup Run Directory & Logging
    # ---------------------------
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.exp_name:
        run_name = f"{args.exp_name}_{timestamp}"
    else:
        run_name = f"{args.encoder_name}_{timestamp}"
    
    run_dir = os.path.join(args.log_dir, run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    
    logger = setup_logging(run_dir)
    device = torch.device(args.device)
    
    logger.info(f"Experiment Directory: {run_dir}")
    logger.info(f"Device: {device}")
    
    # Git & Env Info
    env_info = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "git_commit": get_git_commit_hash(),
        "cmd_args": sys.argv
    }
    
    # ---------------------------
    # 2. Initialize Model
    # ---------------------------
    logger.info(f"Initializing model: {args.encoder_name}")
    try:
        model = smp.DeepLabV3(
            encoder_name=args.encoder_name,
            encoder_depth=5,
            encoder_weights=args.encoder_weights,
            classes=args.classes,
        )
        hooks.encoder_register_hooks(model, args.encoder_hooks)
        hooks.decoder_register_hooks(model, args.decoder_hooks)
    except Exception as e:
        logger.error(f"Failed to initialize model: {e}")
        return

    # ---------------------------
    # 3. Initialize Optimizer & Scaler
    # ---------------------------
    optimizer, optim_config = create_optimizer(model, args)
    scaler = torch.GradScaler("cuda") if args.amp else None
    
    # ---------------------------
    # 4. Resume Logic (Optional)
    # ---------------------------
    start_epoch = 0
    best_acc = 0.0
    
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

    # ---------------------------
    # 5. Save Environment & Args
    # ---------------------------
    # We save these AFTER initializing optimizer so we can record exact optimizer params
    full_config = {
        "args": vars(args),
        "optimizer": optim_config,
        "environment": env_info
    }
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(full_config, f, indent=4)
        logger.info("Configuration saved to args.json")

    # ---------------------------
    # 6. Setup Data & TensorBoard
    # ---------------------------
    writer = SummaryWriter(log_dir=run_dir)
    
    logger.info(f"Loading dataset from {args.dataset_path}...")
    train_dataloader = get_dataloader(
        args.dataset_path, 
        args.batch_size, 
        args.num_workers, 
        augment=args.augment
    )
    
    criterion = torch.nn.CrossEntropyLoss()
    
    if args.amp:
        logger.info("AMP Enabled.")
    
    # ---------------------------
    # 7. Training Loop
    # ---------------------------
    logger.info(f"Starting training loop from epoch {start_epoch+1} to {args.epochs}...")
    
    for epoch in range(start_epoch, args.epochs):
        current_epoch = epoch + 1
        
        epoch_loss, epoch_acc, epoch_iou, epoch_dice = train_one_epoch(
            model=model, 
            dataloader=train_dataloader, 
            criterion=criterion, 
            optimizer=optimizer,
            device=device,
            epoch=current_epoch,
            total_epochs=args.epochs,
            writer=writer,
            scaler=scaler
        )
        
        # Tensorboard Logging
        writer.add_scalar('Metrics/Loss', epoch_loss, current_epoch)
        writer.add_scalar('Metrics/Accuracy', epoch_acc, current_epoch)
        writer.add_scalar('Metrics/IoU', epoch_iou, current_epoch)
        writer.add_scalar('Metrics/Dice', epoch_dice, current_epoch)
        logger.info(f"Epoch: {current_epoch}/{args.epochs} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f} | IoU: {epoch_iou:.4f} | Dice: {epoch_dice:.4f}")
        
        # ---------------------------
        # 8. Checkpointing (Last & Best)
        # ---------------------------
        checkpoint_data = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': epoch_loss,
            'best_acc': best_acc, # Save previous best for reference
            'scaler': scaler.state_dict() if scaler else None,
            'args': vars(args),
            'optimizer_config': optim_config
        }
        
        # Save Last
        torch.save(checkpoint_data, os.path.join(ckpt_dir, "last_model.pth"))

        # Save Best
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            # Update best_acc in dict before saving
            checkpoint_data['best_acc'] = best_acc 
            torch.save(checkpoint_data, os.path.join(ckpt_dir, "best_model.pth"))
            logger.info(f"New best model saved! Acc: {best_acc:.4f}")

    # ---------------------------
    # 9. Final Logs
    # ---------------------------
    hparam_dict = {
        "lr": args.lr,
        "batch_size": args.batch_size,
        "encoder": args.encoder_name,
        "optim": args.optim,
        "augment": args.augment,
        "amp": args.amp
    }
    metric_dict = {
        "hparam/accuracy": best_acc,
        "hparam/final_loss": epoch_loss
    }
    writer.add_hparams(hparam_dict, metric_dict)

    writer.close()
    logger.info(f"Training finished. Results saved to {run_dir}")

if __name__ == "__main__":
    main()
