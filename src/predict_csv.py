from pathlib import Path
import argparse
import pandas as pd
import numpy as np

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from dataset import HerlevDataset
from model import build_model


# =========================
# Config
# =========================
MODEL_PATH = "outputs/checkpoints/best_model.pth"
NUM_CLASSES = 7
IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "normal_superficiel",
    "normal_intermediate",
    "normal_columnar",
    "light_dysplastic",
    "moderate_dysplastic",
    "severe_dysplastic",
    "carcinoma_in_situ",
]

IDX_TO_CLASS = {i: name for i, name in enumerate(CLASS_NAMES)}

OUTPUT_DIR = Path("outputs/predictions")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def load_model():
    model = build_model(num_classes=NUM_CLASSES, pretrained=False)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Predict from a CSV file with true labels.")
    parser.add_argument(
        "--csv",
        type=str,
        required=True,
        help="Path to CSV file, e.g. data/splits/test.csv"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output CSV path"
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    dataset = HerlevDataset(csv_path, transform=get_transform())
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # 直接读原始 CSV，保证 image_path / true_label / true_class 顺序可追踪
    df_input = pd.read_csv(csv_path).reset_index(drop=True)

    required_cols = {"image_path", "label", "class_name"}
    missing = required_cols - set(df_input.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")

    model = load_model()

    all_probs = []
    all_pred_labels = []

    with torch.no_grad():
        for images, _labels in dataloader:
            images = images.to(DEVICE)

            logits = model(images)
            probs = torch.softmax(logits, dim=1)

            pred_labels = torch.argmax(probs, dim=1)

            all_probs.extend(probs.cpu().numpy())
            all_pred_labels.extend(pred_labels.cpu().numpy().tolist())

    if len(df_input) != len(all_pred_labels):
        raise RuntimeError(
            f"Prediction count mismatch: csv={len(df_input)}, preds={len(all_pred_labels)}"
        )

    df_result = df_input.copy()
    df_result = df_result.rename(columns={
        "label": "true_label",
        "class_name": "true_class",
    })

    df_result["pred_label"] = all_pred_labels
    df_result["pred_class"] = [IDX_TO_CLASS[i] for i in all_pred_labels]
    df_result["pred_prob"] = [
        round(float(all_probs[i][all_pred_labels[i]]), 6)
        for i in range(len(all_pred_labels))
    ]
    df_result["is_correct"] = (
        df_result["true_label"].astype(int) == df_result["pred_label"].astype(int)
    ).astype(int)

    for class_idx, class_name in enumerate(CLASS_NAMES):
        df_result[f"prob_{class_name}"] = [
            round(float(prob[class_idx]), 6) for prob in all_probs
        ]

    # 调整列顺序
    base_cols = [
        "image_path",
        "true_label",
        "true_class",
        "pred_label",
        "pred_class",
        "pred_prob",
        "is_correct",
    ]
    prob_cols = [f"prob_{name}" for name in CLASS_NAMES]
    other_cols = [c for c in df_result.columns if c not in base_cols + prob_cols]
    df_result = df_result[base_cols + prob_cols + other_cols]

    # 保存结果
    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_path = OUTPUT_DIR / f"{csv_path.stem}_predictions.csv"

    df_result.to_csv(output_path, index=False, encoding="utf-8-sig")

    # 汇总指标
    y_true = df_result["true_label"].astype(int).tolist()
    y_pred = df_result["pred_label"].astype(int).tolist()

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)

    print("\nPrediction Summary")
    print("-" * 60)
    print(f"Input CSV   : {csv_path}")
    print(f"Output CSV  : {output_path}")
    print(f"Total cases : {len(df_result)}")
    print(f"Accuracy    : {acc:.4f}")

    print("\nClassification Report")
    print("-" * 60)
    print(report)

    print("\nConfusion Matrix")
    print("-" * 60)
    print(cm)

    # 保存文本摘要
    summary_path = OUTPUT_DIR / f"{csv_path.stem}_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Prediction Summary\n")
        f.write("-" * 60 + "\n")
        f.write(f"Input CSV   : {csv_path}\n")
        f.write(f"Output CSV  : {output_path}\n")
        f.write(f"Total cases : {len(df_result)}\n")
        f.write(f"Accuracy    : {acc:.4f}\n\n")

        f.write("Classification Report\n")
        f.write("-" * 60 + "\n")
        f.write(report + "\n")

        f.write("Confusion Matrix\n")
        f.write("-" * 60 + "\n")
        f.write(np.array2string(cm))

    print(f"\nSaved summary to: {summary_path}")


if __name__ == "__main__":
    main()