from pathlib import Path
import argparse
import pandas as pd
from collections import Counter

import torch
from torchvision import transforms
from PIL import Image

from model import build_model


# =========================
# Config
# =========================
MODEL_PATH = "outputs/checkpoints/best_model.pth"
NUM_CLASSES = 7
IMAGE_SIZE = 224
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

CLASS_TO_IDX = {
    "normal_superficiel": 0,
    "normal_intermediate": 1,
    "normal_columnar": 2,
    "light_dysplastic": 3,
    "moderate_dysplastic": 4,
    "severe_dysplastic": 5,
    "carcinoma_in_situ": 6,
}

VALID_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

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


def collect_images(folder_path: str):
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    image_paths = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    ]
    return sorted(image_paths)


def infer_true_class_from_folder(folder_path: str):
    folder_name = Path(folder_path).name
    if folder_name in CLASS_TO_IDX:
        return folder_name
    return None


def predict_one_image(model, image_path: Path, transform):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]

    pred_idx = int(torch.argmax(probs).item())
    pred_class = CLASS_NAMES[pred_idx]
    pred_prob = float(probs[pred_idx].item())

    result = {
        "image_path": str(image_path).replace("\\", "/"),
        "pred_label": pred_idx,
        "pred_class": pred_class,
        "pred_prob": round(pred_prob, 6),
    }

    for i, class_name in enumerate(CLASS_NAMES):
        result[f"prob_{class_name}"] = round(float(probs[i].item()), 6)

    return result


def summarize_results(df: pd.DataFrame, true_class: str | None):
    print("\nSummary")
    print("-" * 60)
    print(f"Total samples: {len(df)}")

    pred_counts = df["pred_class"].value_counts()
    print("\nPredicted class distribution:")
    print(pred_counts.to_string())

    if true_class is not None and "is_correct" in df.columns:
        accuracy = df["is_correct"].mean()
        print(f"\nFolder-level accuracy: {accuracy:.4f}")

        wrong_df = df[df["is_correct"] == 0]
        if len(wrong_df) > 0:
            print("\nTop confusions:")
            confusion_counts = wrong_df["pred_class"].value_counts()
            print(confusion_counts.to_string())
        else:
            print("\nAll predictions are correct for this folder.")


def main():
    parser = argparse.ArgumentParser(description="Batch prediction for a folder of images with optional true label comparison.")
    parser.add_argument(
        "--folder",
        type=str,
        required=True,
        help="Path to folder containing images"
    )
    parser.add_argument(
        "--true_class",
        type=str,
        default=None,
        help="True class name for all images in the folder. If omitted, try to infer from folder name."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output CSV path"
    )
    args = parser.parse_args()

    folder_path = args.folder
    image_paths = collect_images(folder_path)

    if len(image_paths) == 0:
        print("No valid images found in folder.")
        return

    true_class = args.true_class
    if true_class is None:
        true_class = infer_true_class_from_folder(folder_path)

    if true_class is not None and true_class not in CLASS_TO_IDX:
        raise ValueError(
            f"Invalid true_class: {true_class}\n"
            f"Valid classes: {list(CLASS_TO_IDX.keys())}"
        )

    true_label = CLASS_TO_IDX[true_class] if true_class is not None else None

    model = load_model()
    transform = get_transform()

    results = []
    for idx, image_path in enumerate(image_paths, start=1):
        result = predict_one_image(model, image_path, transform)

        if true_class is not None:
            result["true_label"] = true_label
            result["true_class"] = true_class
            result["is_correct"] = int(result["pred_label"] == true_label)

        results.append(result)

        if true_class is not None:
            print(
                f"[{idx}/{len(image_paths)}] {image_path.name} "
                f"-> pred: {result['pred_class']} ({result['pred_prob']:.6f}) "
                f"| true: {true_class} | correct: {result['is_correct']}"
            )
        else:
            print(
                f"[{idx}/{len(image_paths)}] {image_path.name} "
                f"-> pred: {result['pred_class']} ({result['pred_prob']:.6f})"
            )

    df = pd.DataFrame(results)

    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        folder_name = Path(folder_path).name
        output_path = OUTPUT_DIR / f"{folder_name}_predictions.csv"

    # 调整列顺序
    preferred_cols = [
        "image_path",
        "true_label",
        "true_class",
        "pred_label",
        "pred_class",
        "pred_prob",
        "is_correct",
    ]
    prob_cols = [f"prob_{name}" for name in CLASS_NAMES]
    final_cols = [c for c in preferred_cols if c in df.columns] + [c for c in prob_cols if c in df.columns]
    other_cols = [c for c in df.columns if c not in final_cols]
    df = df[final_cols + other_cols]

    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved predictions to: {output_path}")

    summarize_results(df, true_class)


if __name__ == "__main__":
    main()