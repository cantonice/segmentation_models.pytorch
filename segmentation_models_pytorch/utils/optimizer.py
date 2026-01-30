import torch

def create_optimizer(model, args):
    """Creates the optimizer based on arguments."""
    optim_name = args.optimizer.lower()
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