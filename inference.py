import torch
import segmentation_models_pytorch as smp
import os
import argparse
from PIL import Image
import numpy as np
import time  # 新增

def inference(model_path, input_path=None, image_size=(256, 256)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize model (must match training config)
    print("Initializing model architecture...")
    model = smp.UnetPlusPlus(
        encoder_name="resnet34",
        encoder_depth=5,
        encoder_weights="imagenet", # Use same structure as training
        classes=2,
    )

    # Load weights
    if os.path.exists(model_path):
        print(f"Loading weights from {model_path}")
        try:
            state_dict = torch.load(model_path, map_location=device)
            # Handle if state_dict is full checkpoint or just weights
            if 'model_state_dict' in state_dict:
                print("Detected checkpoint format, loading 'model_state_dict'...")
                state_dict = state_dict['model_state_dict']
            
            model.load_state_dict(state_dict)
            print("Weights loaded successfully.")
        except Exception as e:
            print(f"Error loading weights: {e}")
            return
    else:
        print(f"Warning: Model path {model_path} does not exist. Using random weights for demonstration if this is a test run.")
        if not os.path.exists("./weight"):
             # For demonstration if run before training
             pass

    model.to(device)
    model.eval()

    if input_path is not None and os.path.exists(input_path):
        print(f"Loading and preprocessing image: {input_path}")
        img = Image.open(input_path).convert('RGB')
        img = img.resize(image_size)
        img_np = np.array(img).astype(np.float32) / 255.0  # 归一化到0-1
        img_np = np.transpose(img_np, (2, 0, 1))  # HWC -> CHW
        img_tensor = torch.from_numpy(img_np).unsqueeze(0).to(device)  # (1, 3, H, W)
        print(f"Input image tensor shape: {img_tensor.shape}")
        input_tensor = img_tensor
    else:
        # Create dummy input (Batch Size, Channels, Height, Width)
        print("No valid input image provided, using random dummy input.")
        input_tensor = torch.randn(1, 3, image_size[0], image_size[1]).to(device)
        print(f"Dummy input tensor shape: {input_tensor.shape}")

    print("Running inference...")
    with torch.no_grad():
        output = model(input_tensor)
    print(f"Output shape: {output.shape}")
    # Optional: Argmax to get mask
    pred_mask = torch.argmax(output, dim=1)
    print(f"Predicted mask shape: {pred_mask.shape}")

    # 可选：保存mask为图片
    if input_path is not None:
        mask_np = pred_mask.squeeze(0).cpu().numpy().astype(np.uint8) * 255  # 简单可视化
        mask_img = Image.fromarray(mask_np)
        # 新增：保存到脚本同级目录下的 result/{时间戳}
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        result_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result", timestamp)
        os.makedirs(result_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        save_path = os.path.join(result_dir, f"{base_name}_mask.png")
        mask_img.save(save_path)
        print(f"Predicted mask saved to: {save_path}")
    print("Inference finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference script for SMP model")
    # Default path matches train.py save logic
    parser.add_argument("--model_path", type=str, default="./weight/last_model.pth", help="Path to .pth model file")
    parser.add_argument("--input_path", type=str, default=None, help="Path to input image file (optional)")
    parser.add_argument("--image_size", type=int, nargs=2, default=[1536, 1536], help="Input image size as two integers, e.g. 256 256")
    args = parser.parse_args()

    # Ensure parent dir of default exists if just testing
    if not os.path.exists(os.path.dirname(args.model_path)):
        os.makedirs(os.path.dirname(args.model_path), exist_ok=True)

    inference(args.model_path, input_path=args.input_path, image_size=tuple(args.image_size))
