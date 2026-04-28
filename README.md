# Herlev 7-Class Cervical Cell Classification

This project implements an interpretable deep learning framework for seven-class cervical cell classification using the Herlev dataset.

## 1. Task
The task is to classify cervical cell images into seven categories:

1. normal_superficiel
2. normal_intermediate
3. normal_columnar
4. light_dysplastic
5. moderate_dysplastic
6. severe_dysplastic
7. carcinoma_in_situ

## 2. Project Structure

```text
herlev_7class_project/
├── data/
│   ├── raw/
│   │   └── herlev/
│   │       └── New database pictures/
│   ├── splits/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│   └── processed/
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── gradcam.py
│   └── utils.py
├── outputs/
│   ├── checkpoints/
│   ├── metrics/
│   ├── figures/
│   └── gradcam/
├── notebooks/
│   └── eda.ipynb
├── paper/
│   ├── outline.md
│   └── notes.md
├── requirements.txt
├── config.yaml
└── README.md
3. Dataset

The dataset is organized into seven class folders under:

data/raw/herlev/New database pictures/

Each folder name is treated as the class label.

4. Label Mapping
Class Name	Label ID
normal_superficiel	0
normal_intermediate	1
normal_columnar	2
light_dysplastic	3
moderate_dysplastic	4
severe_dysplastic	5
carcinoma_in_situ	6
5. Data Split

The dataset is split into:

training set
validation set
test set

Recommended ratio:

train: 70%
val: 15%
test: 15%

Use stratified split to preserve class distribution.

6. Model

Recommended baseline:

ResNet18

Optional comparison models:

EfficientNet-B0
MobileNetV2
7. Training

Typical settings:

image size: 224 × 224
batch size: 16 or 32
optimizer: Adam
learning rate: 1e-4
loss: CrossEntropyLoss
epochs: 30–50
8. Evaluation

Suggested metrics:

Accuracy
Precision
Recall
F1-score
Macro-F1
Confusion Matrix
9. Interpretability

Grad-CAM is used to visualize important image regions for model predictions.

10. How to Run
Generate data splits
python src/make_splits.py
Train model
python src/train.py
Evaluate model
python src/evaluate.py
Generate Grad-CAM
python src/gradcam.py
11. Paper Title

Interpretable Deep Learning for Seven-Class Cervical Cell Classification Using the Herlev Dataset


---

# 2. 

## `label_map.json` 
```json
{
  "normal_superficiel": 0,
  "normal_intermediate": 1,
  "normal_columnar": 2,
  "light_dysplastic": 3,
  "moderate_dysplastic": 4,
  "severe_dysplastic": 5,
  "carcinoma_in_situ": 6
}
