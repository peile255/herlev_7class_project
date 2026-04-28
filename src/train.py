from pathlib import Path
import argparse
import copy
import random
import json

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import HerlevDataset
from model import build_model


# =========================
# Default Config
# =========================
TRAIN_CSV = "data/splits/train.csv"
VAL_CSV = "data/splits/val.csv"

NUM_CLASSES = 7
IMAGE_SIZE = 224
BATCH_SIZE = 16
LR = 1e-4
EPOCHS = 20
NUM_WORKERS = 0

BASE_OUTPUT_DIR = Path("outputs/checkpoints")
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Train cervical cell classification model.")

    parser.add_argument("--model", type=str, default="resnet18",
                        help="Backbone model name")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--pretrained", type=int, default=1,
                        help="Use pretrained weights: 1=True, 0=False")
    parser.add_argument("--use_aug", type=int, default=1,
                        help="Use data augmentation: 1=True, 0=False")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Custom experiment name")

    parser.add_argument("--train_csv", type=str, default=TRAIN_CSV,
                        help="Path to train CSV")
    parser.add_argument("--val_csv", type=str, default=VAL_CSV,
                        help="Path to validation CSV")

    parser.add_argument("--num_classes", type=int, default=NUM_CLASSES,
                        help="Number of classes")
    parser.add_argument("--image_size", type=int, default=IMAGE_SIZE,
                        help="Input image size")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=LR,
                        help="Learning rate")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="Training epochs")
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS,
                        help="DataLoader workers")

    return parser.parse_args()


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_transforms(image_size: int = 224, use_aug: bool = True):
    if use_aug:
        train_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    return train_transform, val_transform


def build_loaders(
    train_csv: str,
    val_csv: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    use_aug: bool = True
):
    train_transform, val_transform = get_transforms(image_size=image_size, use_aug=use_aug)

    train_dataset = HerlevDataset(train_csv, transform=train_transform)
    val_dataset = HerlevDataset(val_csv, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader


def run_one_epoch(model, loader, criterion, optimizer, device, train: bool = True):
    if train:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            outputs = model(images)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            if train:
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        running_correct += (preds == labels).sum().item()
        total += batch_size

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total

    return epoch_loss, epoch_acc


def main():
    args = parse_args()

    pretrained = bool(args.pretrained)
    use_aug = bool(args.use_aug)

    if args.run_name is None:
        run_name = f"{args.model}_seed{args.seed}_pre{int(pretrained)}_aug{int(use_aug)}"
    else:
        run_name = args.run_name

    output_dir = BASE_OUTPUT_DIR / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Run name: {run_name}")

    train_loader, val_loader = build_loaders(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_aug=use_aug
    )

    model = build_model(
        model_name=args.model,
        num_classes=args.num_classes,
        pretrained=pretrained
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    history_rows = []

    for epoch in range(args.epochs):
        train_loss, train_acc = run_one_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        val_loss, val_acc = run_one_epoch(
            model, val_loader, criterion, optimizer, device, train=False
        )

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        history_rows.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(best_model_wts, output_dir / "best_model.pth")
            print(f"Saved best model with val acc: {best_val_acc:.4f}")

    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), output_dir / "last_model.pth")

    pd.DataFrame(history_rows).to_csv(output_dir / "history.csv", index=False)

    summary = {
        "run_name": run_name,
        "model": args.model,
        "seed": args.seed,
        "pretrained": pretrained,
        "use_aug": use_aug,
        "train_csv": args.train_csv,
        "val_csv": args.val_csv,
        "num_classes": args.num_classes,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "num_workers": args.num_workers,
        "best_val_acc": best_val_acc,
        "device": str(device),
        "output_dir": str(output_dir),
    }

    with open(output_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Training finished. Best val acc: {best_val_acc:.4f}")
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()