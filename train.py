"""
Training script for Phase 1 models.

Supports:
- mode=full: use all training data
- mode=bootstrap: bootstrap WITH replacement for train set (per model seed)
- freeze-backbone: train only classifier/head
- DDP via torchrun
- save checkpoints without overwriting
- print total/trainable parameters after training
"""

import argparse
import os
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from src.data import get_loaders
from src.models import build_model
from src.distributed import init_distributed
from src.utils import seed_everything, is_main_process, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Phase 1 model (full or bootstrap).")

    parser.add_argument("--model", type=str, default="convnext",
                        help="convnext|densenet|efficientnet|alexnet|cnn_fastkan")
    parser.add_argument("--data-dir", type=str, default="data",
                        help="Folder containing train/val/test subfolders")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--outdir", type=str, default="checkpoints")

    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Freeze CNN backbone and train only classifier/head.")

    # Only 2 modes
    parser.add_argument("--mode", type=str, default="full", choices=["full", "bootstrap"])
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--no-stratified-bootstrap", action="store_true")

    return parser.parse_args()


def train_one_model(args: argparse.Namespace) -> None:
    seed_everything(0)
    distributed, local_rank = init_distributed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.outdir, exist_ok=True)

    train_loader, val_loader, num_classes, train_sampler = get_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        distributed=distributed,
        mode=args.mode,
        bootstrap_seed=args.bootstrap_seed,
        stratified_bootstrap=(not args.no_stratified_bootstrap),
        img_size=args.img_size,
        num_workers=args.num_workers,
    )

    model = build_model(args.model, num_classes, freeze_backbone=args.freeze_backbone).to(device)

    if distributed:
        model = DDP(model, device_ids=[local_rank])

    params_to_optimize = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params_to_optimize, lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()

        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        pbar = tqdm(train_loader, disable=not is_main_process())
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            pbar.set_postfix(loss=float(loss))

        # Save checkpoint each epoch (only main process)
        if is_main_process():
            raw_model = model.module if hasattr(model, "module") else model
            tag = args.mode
            ckpt_name = f"{args.model}_{tag}_seed{args.bootstrap_seed}_epoch{epoch}.pt"
            torch.save(raw_model.state_dict(), os.path.join(args.outdir, ckpt_name))

    # Print parameter counts after training
    if is_main_process():
        raw_model = model.module if hasattr(model, "module") else model
        total_params, trainable_params = count_parameters(raw_model)
        print("\n===== MODEL PARAMETERS =====")
        print(f"Model: {args.model}")
        print(f"Mode: {args.mode}")
        if args.mode == "bootstrap":
            print(f"Bootstrap seed: {args.bootstrap_seed} | stratified={not args.no_stratified_bootstrap}")
        print(f"Freeze backbone: {args.freeze_backbone}")
        print(f"Total params: {total_params:,}")
        print(f"Trainable params: {trainable_params:,}")
        print(f"Frozen params: {total_params - trainable_params:,}")
        print("============================\n")


if __name__ == "__main__":
    args = parse_args()
    train_one_model(args)
