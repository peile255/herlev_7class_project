from pathlib import Path
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset


class HerlevDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.csv_path = Path(csv_path)
        self.data = pd.read_csv(self.csv_path)
        self.transform = transform

        required_cols = {"image_path", "label", "class_name"}
        missing = required_cols - set(self.data.columns)
        if missing:
            raise ValueError(f"Missing columns in {csv_path}: {missing}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        image_path = row["image_path"]
        label = int(row["label"])

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label