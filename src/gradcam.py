import os
import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from model import build_model
import yaml
import torch


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_class_names(config):
    if "project" in config and "class_names" in config["project"]:
        return config["project"]["class_names"]
    if "class_names" in config:
        return config["class_names"]
    raise KeyError("Cannot find class_names in config.yaml")


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# 1. 配置
# =========================================================
CONFIG_PATH = "config.yaml"
OUTPUT_DIR = "outputs/gradcam_selected"
CHECKPOINT_PATH = "outputs/checkpoints/best_model.pth"

# 这里手动指定你要生成 Grad-CAM 的 4 张图
# image_path: 图片路径
# true_class: 真实类别（可选，但建议填）
TARGET_SAMPLES = [
    {
        "image_path": "data/raw/herlev/New database pictures/normal_superficiel/157185054-157185079-001-d.bmp",
        "true_class": "normal_superficiel"
    },
    {
        "image_path": "data/raw/herlev/New database pictures/light_dysplastic/153354589-153354597-001.BMP",
        "true_class": "light_dysplastic"
    },
    {
        "image_path": "data/raw/herlev/New database pictures/severe_dysplastic/153826963-153826982-001-d.bmp",
        "true_class": "severe_dysplastic"
    },
    {
        "image_path": "data/raw/herlev/New database pictures/carcinoma_in_situ/149315671-149315740-004.BMP",
        "true_class": "carcinoma_in_situ"
    }
]


# =========================================================
# 2. 图像预处理
# =========================================================
def get_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# =========================================================
# 3. Grad-CAM 类
# =========================================================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_hook = target_layer.register_forward_hook(self.save_activation)
        self.backward_hook = target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        score = output[:, class_idx]
        score.backward()

        gradients = self.gradients[0]          # [C, H, W]
        activations = self.activations[0]      # [C, H, W]

        weights = gradients.mean(dim=(1, 2))   # [C]

        cam = torch.zeros(activations.shape[1:], dtype=torch.float32).to(input_tensor.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = torch.relu(cam)
        cam = cam.cpu().numpy()

        if cam.max() != 0:
            cam = cam / cam.max()

        return cam, class_idx

    def remove_hooks(self):
        self.forward_hook.remove()
        self.backward_hook.remove()


# =========================================================
# 4. 可视化保存
# =========================================================
def show_gradcam_on_image(img_np, cam, alpha=0.4):
    """
    img_np: RGB image, range [0,1]
    cam: [H, W], range [0,1]
    """
    h, w, _ = img_np.shape
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0

    overlay = heatmap * alpha + img_np * (1 - alpha)
    overlay = np.clip(overlay, 0, 1)
    return cam_resized, overlay


def save_result(original_img, overlay_img, save_path, pred_class, pred_prob, true_class=None):
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original_img)
    plt.title("Original", fontsize=16)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(overlay_img)
    if true_class is not None:
        plt.title(f"True: {true_class}\nPred: {pred_class} ({pred_prob:.3f})", fontsize=14)
    else:
        plt.title(f"Pred: {pred_class} ({pred_prob:.3f})", fontsize=14)
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# =========================================================
# 5. 主流程
# =========================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    config = load_config(CONFIG_PATH)
    class_names = load_class_names(config)
    device = get_device()
    print(f"Using device: {device}")

    # build model
    model = build_model(num_classes=len(class_names), pretrained=False)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()

    # ResNet18 最后一层卷积层
    target_layer = model.layer4[-1].conv2
    gradcam = GradCAM(model, target_layer)

    transform = get_transform(config["data"]["image_size"])

    results = []

    for idx, sample in enumerate(TARGET_SAMPLES):
        image_path = sample["image_path"]
        true_class = sample.get("true_class", None)

        if not os.path.exists(image_path):
            print(f"[WARNING] not found: {image_path}")
            continue

        pil_img = Image.open(image_path).convert("RGB")
        original_img = np.array(pil_img).astype(np.float32) / 255.0

        input_tensor = transform(pil_img).unsqueeze(0).to(device)

        with torch.set_grad_enabled(True):
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            pred_prob = probs[0, pred_idx].item()
            pred_class = class_names[pred_idx]

            cam, _ = gradcam.generate(input_tensor, class_idx=pred_idx)

        _, overlay = show_gradcam_on_image(original_img, cam)

        base_name = os.path.splitext(os.path.basename(image_path))[0]
        save_name = f"{idx:02d}_true-{true_class}_pred-{pred_class}.png"
        save_path = os.path.join(OUTPUT_DIR, save_name)

        save_result(
            original_img=original_img,
            overlay_img=overlay,
            save_path=save_path,
            pred_class=pred_class,
            pred_prob=pred_prob,
            true_class=true_class
        )

        print(f"[{idx}] saved -> {save_path}")

        results.append({
            "image_path": image_path,
            "true_class": true_class,
            "pred_class": pred_class,
            "pred_prob": pred_prob,
            "save_path": save_path
        })

    df = pd.DataFrame(results)
    csv_path = os.path.join(OUTPUT_DIR, "selected_gradcam_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved summary to: {csv_path}")

    gradcam.remove_hooks()


if __name__ == "__main__":
    main()