import argparse
import torch

# 1.首先要有一个参数解析器，用来接收传入的参数，或者是说自己想控制的参数
def get_args():
    parser = argparse.ArgumentParser(description="image segmentation train script parameter parser")

    # 数据集
    parser.add_argument("--dataset_path", type=str, default="/root/autodl-tmp/datasets/casting/train_dataset",
                        help="数据集路径,而且下面必须要有image和mask两个子文件夹")
    parser.add_argument("--num_classes", type=int, default=1,
                        help="数据集类别数")
    parser.add_argument("--in_channel", type=int, default=1,
                        help="模型输入channel")
    parser.add_argument("--augment",action="store_true",
                        help="是否开始数据增强操作")    
    
    # 模型参数
    parser.add_argument("--seg_model", type=str, default="Unet",
                        help="分割模型架构,如Unet,Unet++,DeepLabV3...")
    parser.add_argument("--encoder_name", type=str, default="resnet34",
                        help="模型编码器的主干网络")
    parser.add_argument("--encoder_weights", type=str, default="imagenet",
                        help="编码器主干网络的预训练权重")
    
    # 训练超参数
    parser.add_argument("--save_path", type=str, default="checkpoints",
                        help="实验weights保存目录路径,")
    parser.add_argument("--log_dir", type=str, default="./logs",
                        help="实验logs保存目录路径,")
    parser.add_argument("--sub_dir", type=str, 
                        help="logs子文件夹命名保存目录路径,")   
    parser.add_argument("--epochs", type=int, default="100",
                        help="模型训练轮数")
    parser.add_argument("--batch_size", type=int, default=8, 
                        help="训练的batch_size")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="数据装载器的子进程数量")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="模型训练的设备,有GPU用GPU.")
    parser.add_argument("--loss", type=str, default="FocalLoss", 
                        help="损失函数类型,如DiceLoss, BCEWithLogitsLoss")
    parser.add_argument("--metrics", nargs="+", choices=["iou_score", "f1_score"], default=["iou_score", "f1_score"],
                        help="选择评价指标，如 --metrics iou_score f1_score" )
    parser.add_argument("--optimizer", type=str, default="Adam", 
                        help="优化器类型,如Adam, SGD")
    parser.add_argument("--lr",type=float,default=1e-3, 
                        help="学习率")
    parser.add_argument("--momentum", type=float, default=0.9, 
                        help="SGD的动量")
    parser.add_argument("--nesterov", action="store_true", 
                        help="为SGD元注入Nesterov动力")
    parser.add_argument("--weight_decay", type=float, default=0.0, 
                        help="重量衰减,L2惩罚")
    parser.add_argument("--resume", type=str, default=None,
                        help="从中恢复训练的检查点.pth的路径")
    parser.add_argument("--amp", action="store_true",
                        help="是否启动自动混合精度训练")
    parser.add_argument("--verbose", action="store_true",
                        help="是否显示详细信息")

    # 可视化操作
    parser.add_argument("--encoder_hooks", nargs="+", type=str, default=["layer1"],
                        help="设置编码器logger记录feature map钩子位置")
    parser.add_argument("--decoder_hooks", nargs="+", type=str, default=["layer1"],
                        help="设置解码器logger记录feature map钩子位置")
    return parser.parse_args()