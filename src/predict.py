from pathlib import Path
import argparse
import json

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


def predict_image(image_path: str):
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    transform = get_transform()
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    model = load_model()

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        pred_class = CLASS_NAMES[pred_idx]
        pred_prob = float(probs[pred_idx].item())

    prob_dict = {
        CLASS_NAMES[i]: float(probs[i].item())
        for i in range(len(CLASS_NAMES))
    }

    result = {
        "image_path": str(image_path).replace("\\", "/"),
        "pred_label": pred_idx,
        "pred_class": pred_class,
        "pred_prob": round(pred_prob, 6),
        "all_class_probabilities": {
            k: round(v, 6) for k, v in prob_dict.items()
        }
    }

    return result


def save_result(result: dict):
    image_stem = Path(result["image_path"]).stem
    save_path = OUTPUT_DIR / f"{image_stem}_prediction.txt"

    with open(save_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(result, indent=2, ensure_ascii=False))

    return save_path


def main():
    parser = argparse.ArgumentParser(description="Predict one cervical cell image.")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image"
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save prediction result to a txt/json-like text file"
    )

    args = parser.parse_args()

    result = predict_image(args.image)

    print("\nPrediction Result")
    print("-" * 50)
    print(f"Image       : {result['image_path']}")
    print(f"Pred Label  : {result['pred_label']}")
    print(f"Pred Class  : {result['pred_class']}")
    print(f"Pred Prob   : {result['pred_prob']:.6f}")

    print("\nAll Class Probabilities")
    print("-" * 50)
    for class_name, prob in result["all_class_probabilities"].items():
        print(f"{class_name:25s} {prob:.6f}")

    if args.save:
        save_path = save_result(result)
        print(f"\nSaved result to: {save_path}")


if __name__ == "__main__":
    main()