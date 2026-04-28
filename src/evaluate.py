from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from dataset import HerlevDataset
from model import build_model


# =========================
# Default Config
# =========================
TEST_CSV = "data/splits/test.csv"
NUM_CLASSES = 7
IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0

CLASS_NAMES = [
    "normal_superficiel",
    "normal_intermediate",
    "normal_columnar",
    "light_dysplastic",
    "moderate_dysplastic",
    "severe_dysplastic",
    "carcinoma_in_situ",
]

BASE_METRICS_DIR = Path("outputs/metrics")
BASE_METRICS_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate cervical cell classification model.")

    parser.add_argument("--model", type=str, default="resnet18",
                        help="Backbone model name")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to best_model.pth")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Experiment name for saving metrics")

    parser.add_argument("--test_csv", type=str, default=TEST_CSV,
                        help="Path to test CSV")
    parser.add_argument("--num_classes", type=int, default=NUM_CLASSES,
                        help="Number of classes")
    parser.add_argument("--image_size", type=int, default=IMAGE_SIZE,
                        help="Input image size")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                        help="Batch size")
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS,
                        help="DataLoader workers")

    return parser.parse_args()


def get_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def build_loader(test_csv: str, image_size: int, batch_size: int, num_workers: int):
    test_dataset = HerlevDataset(test_csv, transform=get_transform(image_size=image_size))

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    return test_loader


def save_confusion_matrix_figure(cm: np.ndarray, class_names, save_path: Path):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    args = parse_args()

    if args.run_name is None:
        run_name = Path(args.checkpoint).parent.name
    else:
        run_name = args.run_name

    metrics_dir = BASE_METRICS_DIR / run_name
    metrics_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Run name: {run_name}")

    test_loader = build_loader(
        test_csv=args.test_csv,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    model = build_model(
        model_name=args.model,
        num_classes=args.num_classes,
        pretrained=False
    )
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    all_true = []
    all_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)

            all_true.extend(labels.cpu().numpy().tolist())
            all_pred.extend(preds.cpu().numpy().tolist())

    acc = accuracy_score(all_true, all_pred)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        all_true, all_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        all_true, all_pred, average="weighted", zero_division=0
    )

    cls_report = classification_report(
        all_true,
        all_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    cm = confusion_matrix(all_true, all_pred)

    print("\nOverall Metrics")
    print("-" * 60)
    print(f"Accuracy           : {acc:.4f}")
    print(f"Macro Precision    : {macro_p:.4f}")
    print(f"Macro Recall       : {macro_r:.4f}")
    print(f"Macro F1           : {macro_f1:.4f}")
    print(f"Weighted Precision : {weighted_p:.4f}")
    print(f"Weighted Recall    : {weighted_r:.4f}")
    print(f"Weighted F1        : {weighted_f1:.4f}")

    print("\nClassification Report")
    print("-" * 60)
    print(cls_report)

    print("\nConfusion Matrix")
    print("-" * 60)
    print(cm)

    # Save summary text
    summary_txt_path = metrics_dir / "classification_report.txt"
    with open(summary_txt_path, "w", encoding="utf-8") as f:
        f.write(f"Run name: {run_name}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Checkpoint: {args.checkpoint}\n\n")

        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Macro Precision: {macro_p:.4f}\n")
        f.write(f"Macro Recall: {macro_r:.4f}\n")
        f.write(f"Macro F1: {macro_f1:.4f}\n")
        f.write(f"Weighted Precision: {weighted_p:.4f}\n")
        f.write(f"Weighted Recall: {weighted_r:.4f}\n")
        f.write(f"Weighted F1: {weighted_f1:.4f}\n\n")

        f.write("Classification Report:\n")
        f.write(cls_report)

    # Save JSON summary
    summary_json = {
        "run_name": run_name,
        "model": args.model,
        "checkpoint": args.checkpoint,
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
    }
    with open(metrics_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    # Save per-class table
    report_dict = classification_report(
        all_true,
        all_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
        output_dict=True
    )
    pd.DataFrame(report_dict).transpose().to_csv(metrics_dir / "classification_report.csv")

    # Save confusion matrix text
    np.savetxt(metrics_dir / "confusion_matrix.txt", cm, fmt="%d")

    # Save confusion matrix figure
    save_confusion_matrix_figure(
        cm=cm,
        class_names=CLASS_NAMES,
        save_path=metrics_dir / "confusion_matrix.png"
    )

    print(f"\nSaved classification report to: {summary_txt_path}")
    print(f"Saved classification report CSV to: {metrics_dir / 'classification_report.csv'}")
    print(f"Saved confusion matrix txt to: {metrics_dir / 'confusion_matrix.txt'}")
    print(f"Saved confusion matrix figure to: {metrics_dir / 'confusion_matrix.png'}")
    print(f"Saved metrics JSON to: {metrics_dir / 'metrics_summary.json'}")


if __name__ == "__main__":
    main()