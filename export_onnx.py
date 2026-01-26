import torch
import segmentation_models_pytorch as smp
import os
import argparse

def export_onnx(model_path, output_path, image_size=(256, 256)):
    # Run export on CPU for stability
    device = torch.device("cpu")
    print(f"Using device: {device} for export")

    # Initialize model
    print("Initializing model...")
    model = smp.UnetPlusPlus(
        encoder_name="resnet34",
        encoder_depth=5,
        encoder_weights="imagenet",
        classes=2,
    )

    if os.path.exists(model_path):
        print(f"Loading weights from {model_path}")
        try:
            state_dict = torch.load(model_path, map_location=device)
            if 'model_state_dict' in state_dict:
                state_dict = state_dict['model_state_dict']
            model.load_state_dict(state_dict)
            print("Weights loaded.")
        except Exception as e:
            print(f"Error loading weights: {e}")
            return
    else:
        print(f"Warning: Model file {model_path} not found. Exporting model with random initialized weights.")

    model.to(device)
    model.eval()

    # Create dummy input
    dummy_input = torch.randn(1, 3, image_size[0], image_size[1], requires_grad=True).to(device)

    print(f"Exporting to {output_path}...")
    try:
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
        )
        print(f"ONNX export successful: {output_path}")
    except Exception as e:
        print(f"Export failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="./weight/best_model.pth", help="Path to input .pth file")
    parser.add_argument("--output_path", type=str, default="./weight/model.onnx", help="Path to output .onnx file")
    args = parser.parse_args()

    # Ensure output directory exists
    if not os.path.exists(os.path.dirname(args.output_path)):
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    export_onnx(args.model_path, args.output_path)
