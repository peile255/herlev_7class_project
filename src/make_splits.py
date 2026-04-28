from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# =========================
# Config
# =========================
DATA_DIR = Path("data/raw/herlev/New database pictures")
OUTPUT_DIR = Path("data/splits")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {
    "normal_superficiel": 0,
    "normal_intermediate": 1,
    "normal_columnar": 2,
    "light_dysplastic": 3,
    "moderate_dysplastic": 4,
    "severe_dysplastic": 5,
    "carcinoma_in_situ": 6,
}

VALID_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def collect_samples() -> pd.DataFrame:
    rows = []

    for class_name, label in LABEL_MAP.items():
        class_dir = DATA_DIR / class_name
        if not class_dir.exists():
            print(f"Warning: missing folder {class_dir}")
            continue

        for img_path in class_dir.iterdir():
            if img_path.is_file() and img_path.suffix.lower() in VALID_EXTS:
                rows.append({
                    "image_path": str(img_path).replace("\\", "/"),
                    "label": label,
                    "class_name": class_name,
                })

    df = pd.DataFrame(rows)
    return df


def main():
    df = collect_samples()
    print(f"Total samples: {len(df)}")

    # First split: train vs temp
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label"],
        random_state=42
    )

    # Second split: val vs test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=42
    )

    train_df = train_df.sort_values(["label", "image_path"]).reset_index(drop=True)
    val_df = val_df.sort_values(["label", "image_path"]).reset_index(drop=True)
    test_df = test_df.sort_values(["label", "image_path"]).reset_index(drop=True)

    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUTPUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("Saved:")
    print(f"  {OUTPUT_DIR / 'train.csv'} -> {len(train_df)} samples")
    print(f"  {OUTPUT_DIR / 'val.csv'} -> {len(val_df)} samples")
    print(f"  {OUTPUT_DIR / 'test.csv'} -> {len(test_df)} samples")

    print("\nClass distribution:")
    print("Train:")
    print(train_df["class_name"].value_counts())
    print("\nVal:")
    print(val_df["class_name"].value_counts())
    print("\nTest:")
    print(test_df["class_name"].value_counts())


if __name__ == "__main__":
    main()