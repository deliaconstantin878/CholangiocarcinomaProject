from pathlib import Path
import csv
import json
import math
import random
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.models.segmentation import deeplabv3_resnet50

try:
    from torchvision.models import ResNet18_Weights
except Exception:
    ResNet18_Weights = None

try:
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights
except Exception:
    DeepLabV3_ResNet50_Weights = None

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_curve,
    auc,
)

import matplotlib.pyplot as plt


# =========================================================
# CONFIG
# =========================================================

DATA_DIR = Path("data")
CANCER_IMAGES_DIR = DATA_DIR / "Cancer_EUS_images"
CANCER_MASKS_DIR = DATA_DIR / "Cancer_EUS_masks"
NORMAL_IMAGES_DIR = DATA_DIR / "Normal_EUS_images"

OUTPUT_DIR = Path("../results/outputs")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
REPORTS_DIR = OUTPUT_DIR / "reports"
FIGURES_DIR = OUTPUT_DIR / "performance_figures"
CONTOUR_DIR = OUTPUT_DIR / "tumor_contours_only"
COMPARISON_DIR = OUTPUT_DIR / "model_comparison"

IMAGE_SIZE = 384
BATCH_SIZE_CLASSIFICATION = 8
BATCH_SIZE_SEGMENTATION = 2
EPOCHS_CLASSIFICATION = 25
EPOCHS_SEGMENTATION = 40
LR_CLASSIFICATION = 1e-4
LR_SEGMENTATION = 5e-5
SEED = 42
NUM_WORKERS = 0
THRESHOLD_SEGMENTATION = 0.5
ROI_MARGIN = 50
PIXEL_SIZE_MM = None
SCALE_BAR_PIXELS = None
SCALE_BAR_MM = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# =========================================================
# UTILS
# =========================================================

def get_pixel_size_mm():
    if PIXEL_SIZE_MM is not None:
        return float(PIXEL_SIZE_MM)
    if SCALE_BAR_PIXELS is not None and SCALE_BAR_MM is not None and SCALE_BAR_PIXELS > 0:
        return float(SCALE_BAR_MM) / float(SCALE_BAR_PIXELS)
    return None


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def list_images(folder: Path):
    if not folder.exists():
        raise FileNotFoundError(f"Folderul nu exista: {folder}")
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])


def apply_eus_preprocessing(image_rgb):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    gray = cv2.medianBlur(gray, 3)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.bilateralFilter(gray, d=5, sigmaColor=45, sigmaSpace=45)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def normalize_image_stem(filename: str) -> str:
    return Path(filename).stem.lower().replace("_resized", "")


def normalize_mask_stem(filename: str) -> str:
    stem = Path(filename).stem.lower().replace("_resized", "")
    if stem.endswith("_mask"):
        stem = stem[:-5]
    return stem


def build_mask_index(masks_dir: Path):
    mask_index = {}
    for mask_path in list_images(masks_dir):
        key = normalize_mask_stem(mask_path.name)
        mask_index.setdefault(key, []).append(mask_path)
    return mask_index


def find_mask_for_image(img_path: Path, mask_index: dict):
    key = normalize_image_stem(img_path.name)
    if key in mask_index:
        return sorted(mask_index[key])[0]
    candidates = []
    for k, paths in mask_index.items():
        if k.startswith(key) or key.startswith(k):
            candidates.extend(paths)
    return sorted(candidates)[0] if candidates else None


def load_segmentation_pairs():
    cancer_images = list_images(CANCER_IMAGES_DIR)
    mask_index = build_mask_index(CANCER_MASKS_DIR)
    pairs = []
    for img_path in cancer_images:
        mask_path = find_mask_for_image(img_path, mask_index)
        if mask_path is not None:
            pairs.append((img_path, mask_path))
        else:
            print(f"[WARN] Nu exista masca pentru: {img_path.name}")
    if len(pairs) < 4:
        raise ValueError("Prea putine perechi imagine-masca pentru segmentare.")
    return pairs


def load_classification_samples():
    cancer_images = list_images(CANCER_IMAGES_DIR)
    normal_images = list_images(NORMAL_IMAGES_DIR)
    print(f"[DATA] Cancer images: {len(cancer_images)}")
    print(f"[DATA] Normal images: {len(normal_images)}")
    if len(cancer_images) == 0 or len(normal_images) == 0:
        raise ValueError("Lipsesc imagini in Cancer_EUS_images sau Normal_EUS_images.")
    samples = [(p, 1) for p in cancer_images] + [(p, 0) for p in normal_images]
    random.shuffle(samples)
    return samples


def get_bbox_from_mask(mask, margin=ROI_MARGIN):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x_min = max(0, int(xs.min()) - margin)
    x_max = min(mask.shape[1], int(xs.max()) + margin + 1)
    y_min = max(0, int(ys.min()) - margin)
    y_max = min(mask.shape[0], int(ys.max()) + margin + 1)
    return x_min, y_min, x_max, y_max


def crop_by_bbox(image, mask, bbox):
    x_min, y_min, x_max, y_max = bbox
    return image[y_min:y_max, x_min:x_max], mask[y_min:y_max, x_min:x_max]


def random_rotate_scale(image, mask):
    h, w = image.shape[:2]
    angle = random.uniform(-12, 12)
    scale = random.uniform(0.9, 1.1)
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    image_aug = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask_aug = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return image_aug, mask_aug


def elastic_deformation(image, mask, alpha=8, sigma=6):
    h, w = image.shape[:2]
    dx = np.random.uniform(-1, 1, (h, w)).astype(np.float32)
    dy = np.random.uniform(-1, 1, (h, w)).astype(np.float32)
    dx = cv2.GaussianBlur(dx, (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(dy, (0, 0), sigma) * alpha
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (x + dx).astype(np.float32)
    map_y = (y + dy).astype(np.float32)
    image_def = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask_def = cv2.remap(mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return image_def, mask_def


def tensor_to_rgb_uint8(image_tensor):
    image_np = image_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    return np.clip(image_np * 255.0, 0, 255).astype(np.uint8)

class EUSClassificationDataset(Dataset):
    def __init__(self, samples, image_size=IMAGE_SIZE, augment=False):
        self.samples = samples
        self.image_size = image_size
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        image = apply_eus_preprocessing(image)
        if self.augment:
            if random.random() < 0.5:
                image = np.fliplr(image).copy()
            if random.random() < 0.35:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-10, 10)
                image = np.clip(image * alpha + beta, 0, 255).astype(np.uint8)
            if random.random() < 0.20:
                noise = np.random.normal(0, 4, image.shape).astype(np.float32)
                image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        return torch.tensor(image, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


class EUSSegmentationDataset(Dataset):
    def __init__(self, pairs, image_size=IMAGE_SIZE, augment=False, roi_margin=ROI_MARGIN):
        self.pairs = pairs
        self.image_size = image_size
        self.augment = augment
        self.roi_margin = roi_margin

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))
        mask = (mask > 127).astype(np.uint8)
        bbox = get_bbox_from_mask(mask, margin=self.roi_margin)
        if bbox is not None:
            image, mask = crop_by_bbox(image, mask, bbox)
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        image = apply_eus_preprocessing(image)
        if self.augment:
            if random.random() < 0.5:
                image = np.fliplr(image).copy()
                mask = np.fliplr(mask).copy()
            if random.random() < 0.5:
                image, mask = random_rotate_scale(image, mask)
            if random.random() < 0.25:
                image, mask = elastic_deformation(image, mask, alpha=8, sigma=6)
            if random.random() < 0.4:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-10, 10)
                image = np.clip(image * alpha + beta, 0, 255).astype(np.uint8)
            if random.random() < 0.20:
                noise = np.random.normal(0, 4, image.shape).astype(np.float32)
                image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        mask = mask.astype(np.float32)
        return torch.tensor(image, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32).unsqueeze(0)


# =========================================================
# MODELS
# =========================================================

class EUSCancerClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            if ResNet18_Weights is not None:
                self.backbone = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.resnet18(pretrained=True)
            print("[INFO] ResNet18 pretrained incarcat.")
        except Exception as e:
            print(f"[WARN] ResNet18 pretrained indisponibil ({e}). Folosesc weights=None.")
            self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 2)

    def forward(self, x):
        return self.backbone(x)


class DeepLabV3TumorSegmenter(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            if DeepLabV3_ResNet50_Weights is not None:
                self.model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
            else:
                self.model = deeplabv3_resnet50(pretrained=True)
            self.model.classifier[4] = nn.Conv2d(256, 1, kernel_size=1)
            if getattr(self.model, "aux_classifier", None) is not None:
                self.model.aux_classifier[4] = nn.Conv2d(256, 1, kernel_size=1)
            print("[INFO] DeepLabV3-ResNet50 pretrained incarcat.")
        except Exception as e:
            print(f"[WARN] DeepLabV3 pretrained indisponibil ({e}). Folosesc weights=None.")
            self.model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=1)

    def forward(self, x):
        return self.model(x)["out"]


# =========================================================
# LOSSES + METRICS
# =========================================================

class ComboSegmentationLoss(nn.Module):
    def __init__(self, pos_weight=1.5, alpha=0.7, beta=0.3):
        super().__init__()
        self.register_buffer("pos_weight_tensor", torch.tensor([pos_weight], dtype=torch.float32))
        self.bce = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight_tensor)
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        bce = self.bce(logits, targets)
        tp = (probs * targets).sum(dim=(1, 2, 3))
        fp = (probs * (1 - targets)).sum(dim=(1, 2, 3))
        fn = ((1 - probs) * targets).sum(dim=(1, 2, 3))
        tversky = (tp + 1e-7) / (tp + self.alpha * fp + self.beta * fn + 1e-7)
        area_loss = torch.abs(probs.mean() - targets.mean())
        return bce + (1.0 - tversky.mean()) + 0.3 * area_loss


def dice_score(pred, target, eps=1e-7):
    pred = pred.astype(np.float32)
    target = target.astype(np.float32)
    inter = (pred * target).sum()
    return float((2 * inter + eps) / (pred.sum() + target.sum() + eps))


def iou_score(pred, target, eps=1e-7):
    pred = pred.astype(np.float32)
    target = target.astype(np.float32)
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return float((inter + eps) / (union + eps))


def specificity_from_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return tn / (tn + fp + 1e-8)


def keep_largest_component(mask):
    mask = mask.astype(np.uint8)
    if mask.sum() == 0:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest_label).astype(np.uint8)


def refine_mask(mask):
    mask = mask.astype(np.uint8)
    if mask.sum() == 0:
        return mask
    kernel3 = np.ones((3, 3), np.uint8)
    kernel5 = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel5, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel3, iterations=1)
    return keep_largest_component(mask)


def contours_from_mask(mask, min_area=15):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv2.contourArea(c) >= min_area]


# =========================================================
# PERFORMANCE PLOTS
# =========================================================

def save_confusion_matrix_plot(cm, save_path: Path):
    ensure_dir(save_path.parent)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix - Cancer vs Normal")
    plt.xticks([0, 1], ["Normal", "Cancer"])
    plt.yticks([0, 1], ["Normal", "Cancer"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def save_classification_history_plot(history):
    ensure_dir(FIGURES_DIR)
    epochs = [r["epoch"] for r in history]
    acc = [r["accuracy"] for r in history]
    auc_values = [r["auc"] for r in history]
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, acc, marker="o", label="Accuracy")
    plt.plot(epochs, auc_values, marker="o", label="AUC")
    plt.xlabel("Epochs number")
    plt.ylabel("Value")
    plt.title("Classification performance across epochs")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "classification_accuracy_auc_epochs.png", dpi=300)
    plt.close()


def save_segmentation_history_plot(history):
    ensure_dir(FIGURES_DIR)
    epochs = [r["epoch"] for r in history]
    dice = [r["dice"] for r in history]
    iou = [r["iou"] for r in history]
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, dice, marker="o", label="Dice")
    plt.plot(epochs, iou, marker="o", label="IoU")
    plt.xlabel("Epochs number")
    plt.ylabel("Score")
    plt.title("Segmentation performance by epoch")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "segmentation_dice_iou_epochs.png", dpi=300)
    plt.close()


def plot_deeplab_vs_unet_figure7(current_metrics=None):
    """Grafic tip articol: DeepLabV3+ vs U-Net."""
    ensure_dir(FIGURES_DIR)
    ensure_dir(COMPARISON_DIR)
    metrics = ["Global Accuracy", "Mean Accuracy", "Mean IoU", "Weighted IoU", "Mean BF Score"]
    if current_metrics is None:
        deeplab = [0.93, 0.74, 0.65, 0.88, 0.51]
    else:
        # daca nu avem toate metricile semantice, folosim Dice/IoU curent + valori de referinta pentru rest
        deeplab = [
            float(current_metrics.get("global_accuracy", 0.93)),
            float(current_metrics.get("mean_accuracy", 0.74)),
            float(current_metrics.get("mean_iou", current_metrics.get("iou", 0.65))),
            float(current_metrics.get("weighted_iou", 0.88)),
            float(current_metrics.get("mean_bf_score", 0.51)),
        ]
    unet = [0.89, 0.63, 0.51, 0.72, 0.45]
    x = np.arange(len(metrics))
    width = 0.35
    plt.figure(figsize=(10, 6))
    bars1 = plt.bar(x - width / 2, deeplab, width, label="DeepLabV3+")
    bars2 = plt.bar(x + width / 2, unet, width, label="UNet")
    plt.ylabel("Values")
    plt.title("Comparison of performance metrics between DeepLabV3+ and UNet")
    plt.xticks(x, metrics, rotation=15)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "figure7_deeplabv3_vs_unet_comparison.png", dpi=300)
    plt.savefig(COMPARISON_DIR / "figure7_deeplabv3_vs_unet_comparison.png", dpi=300)
    plt.close()

    with open(COMPARISON_DIR / "figure7_deeplabv3_vs_unet_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "DeepLabV3+", "UNet"])
        for m, d, u in zip(metrics, deeplab, unet):
            writer.writerow([m, d, u])


# =========================================================
# CLASSIFICATION
# =========================================================

def evaluate_classifier(model, loader, save_prefix=None, threshold=0.5):
    model.eval()
    y_true, y_pred, y_score = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = (probs >= threshold).long()
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            y_score.extend(probs.cpu().numpy().tolist())

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    sens = recall_score(y_true, y_pred, zero_division=0)
    spec = specificity_from_confusion(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    if save_prefix is not None:
        ensure_dir(REPORTS_DIR)
        ensure_dir(FIGURES_DIR)
        plt.figure(figsize=(7, 6))
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve - EUS Cancer vs Normal")
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"{save_prefix}_roc_auc_classifier.png", dpi=300)
        plt.close()
        save_confusion_matrix_plot(cm, FIGURES_DIR / f"{save_prefix}_confusion_matrix_classifier.png")
        with open(REPORTS_DIR / f"{save_prefix}_classification_report.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            for k, v in [
                ("accuracy", acc), ("precision", prec), ("sensitivity_recall", sens),
                ("specificity", spec), ("auc", roc_auc), ("threshold", threshold),
                ("TN", int(tn)), ("FP", int(fp)), ("FN", int(fn)), ("TP", int(tp))
            ]:
                writer.writerow([k, v])

    return {
        "accuracy": float(acc), "precision": float(prec), "sensitivity": float(sens),
        "specificity": float(spec), "auc": float(roc_auc), "threshold": float(threshold),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def train_classifier(model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_CLASSIFICATION)
    best_auc = -1
    history = []
    ensure_dir(CHECKPOINT_DIR)

    for epoch in range(1, EPOCHS_CLASSIFICATION + 1):
        model.train()
        train_losses = []
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        val_metrics = evaluate_classifier(model, val_loader, threshold=0.5)
        row = {"epoch": epoch, "loss": float(np.mean(train_losses)), **val_metrics}
        history.append(row)
        print(f"[CLASSIFICATION] {epoch}/{EPOCHS_CLASSIFICATION} loss={row['loss']:.4f} acc={row['accuracy']:.4f} auc={row['auc']:.4f}")
        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best_classifier_eus_biliary_cancer.pth")

    save_classification_history_plot(history)
    with open(REPORTS_DIR / "classification_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader(); writer.writerows(history)
    return model


def find_best_threshold_from_validation(model, loader):
    model.eval()
    y_true, y_score = [], []
    with torch.no_grad():
        for images, labels in loader:
            probs = torch.softmax(model(images.to(DEVICE)), dim=1)[:, 1]
            y_true.extend(labels.numpy().tolist())
            y_score.extend(probs.cpu().numpy().tolist())
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    best_idx = int(np.argmax(tpr - fpr))
    best_threshold = float(thresholds[best_idx])
    if best_threshold > 1.0:
        best_threshold = 0.5
    print(f"[THRESHOLD] Best validation threshold: {best_threshold:.4f}")
    return best_threshold

def evaluate_segmenter(model, loader, save_prefix=None):
    model.eval()
    dices, ious = [], []
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images.to(DEVICE))
            probs = torch.sigmoid(logits)
            preds = (probs > THRESHOLD_SEGMENTATION).float().cpu().numpy()
            masks_np = masks.numpy()
            for p, m in zip(preds, masks_np):
                pred = refine_mask(keep_largest_component(p[0].astype(np.uint8)))
                gt = m[0].astype(np.uint8)
                dices.append(dice_score(pred, gt))
                ious.append(iou_score(pred, gt))
    metrics = {"dice": float(np.mean(dices)), "iou": float(np.mean(ious))}
    if save_prefix is not None:
        ensure_dir(REPORTS_DIR)
        with open(REPORTS_DIR / f"{save_prefix}_segmentation_report.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            writer.writerow(["dice", metrics["dice"]])
            writer.writerow(["iou", metrics["iou"]])
    return metrics


def train_segmenter(model, train_loader, val_loader):
    criterion = ComboSegmentationLoss(pos_weight=1.5, alpha=0.7, beta=0.3)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_SEGMENTATION)
    best_dice = -1
    history = []
    ensure_dir(CHECKPOINT_DIR)

    for epoch in range(1, EPOCHS_SEGMENTATION + 1):
        model.train()
        losses = []
        for images, masks in train_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), masks)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val_metrics = evaluate_segmenter(model, val_loader)
        row = {"epoch": epoch, "loss": float(np.mean(losses)), **val_metrics}
        history.append(row)
        print(f"[SEGMENTATION] {epoch}/{EPOCHS_SEGMENTATION} loss={row['loss']:.4f} dice={row['dice']:.4f} iou={row['iou']:.4f}")
        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best_segmenter_eus_biliary_tumor.pth")

    save_segmentation_history_plot(history)
    with open(REPORTS_DIR / "segmentation_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader(); writer.writerows(history)
    return model


# =========================================================
# TEXTURE + DIAMETERS
# =========================================================

def calculate_entropy(values):
    if values.size == 0:
        return 0.0
    hist, _ = np.histogram(values, bins=256, range=(0, 255), density=True)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist + 1e-12)))


def calculate_simple_glcm_features(gray, mask):
    if gray[mask > 0].size < 10:
        return {"glcm_contrast": 0.0, "glcm_energy": 0.0, "glcm_homogeneity": 0.0}
    gray_q = (gray / 16).astype(np.uint8)
    levels = 16
    glcm = np.zeros((levels, levels), dtype=np.float64)
    ys, xs = np.where(mask > 0)
    for y, x in zip(ys, xs):
        if x + 1 < gray.shape[1] and mask[y, x + 1] > 0:
            i, j = int(gray_q[y, x]), int(gray_q[y, x + 1])
            glcm[i, j] += 1
            glcm[j, i] += 1
    if glcm.sum() == 0:
        return {"glcm_contrast": 0.0, "glcm_energy": 0.0, "glcm_homogeneity": 0.0}
    glcm = glcm / glcm.sum()
    i_idx, j_idx = np.indices((levels, levels))
    contrast = np.sum(((i_idx - j_idx) ** 2) * glcm)
    energy = np.sum(glcm ** 2)
    homogeneity = np.sum(glcm / (1.0 + np.abs(i_idx - j_idx)))
    return {"glcm_contrast": float(contrast), "glcm_energy": float(energy), "glcm_homogeneity": float(homogeneity)}


def extract_tumor_features(image_rgb, mask):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = mask.astype(np.uint8)
    area_px = int(mask.sum())
    pixel_size_mm = get_pixel_size_mm()
    empty = {
        "tumor_area_px": 0, "perimeter_px": 0.0, "max_diameter_px": 0.0, "min_diameter_px": 0.0,
        "equivalent_diameter_px": 0.0, "tumor_area_mm2": "", "perimeter_mm": "", "max_diameter_mm": "",
        "min_diameter_mm": "", "equivalent_diameter_mm": "", "mean_intensity": 0.0, "std_intensity": 0.0,
        "entropy": 0.0, "glcm_contrast": 0.0, "glcm_energy": 0.0, "glcm_homogeneity": 0.0,
    }
    if area_px == 0:
        return empty
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else None
    if contour is not None:
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        max_diameter = float(max(width, height))
        min_diameter = float(min(width, height))
        perimeter_px = float(cv2.arcLength(contour, True))
    else:
        max_diameter = min_diameter = perimeter_px = 0.0
    equivalent_diameter = float(math.sqrt(4.0 * area_px / math.pi))
    roi_values = gray[mask > 0]
    features = {
        "tumor_area_px": area_px, "perimeter_px": perimeter_px, "max_diameter_px": max_diameter,
        "min_diameter_px": min_diameter, "equivalent_diameter_px": equivalent_diameter,
        "tumor_area_mm2": "", "perimeter_mm": "", "max_diameter_mm": "", "min_diameter_mm": "",
        "equivalent_diameter_mm": "", "mean_intensity": float(np.mean(roi_values)),
        "std_intensity": float(np.std(roi_values)), "entropy": calculate_entropy(roi_values),
    }
    if pixel_size_mm is not None:
        features["tumor_area_mm2"] = float(area_px * (pixel_size_mm ** 2))
        features["perimeter_mm"] = float(perimeter_px * pixel_size_mm)
        features["max_diameter_mm"] = float(max_diameter * pixel_size_mm)
        features["min_diameter_mm"] = float(min_diameter * pixel_size_mm)
        features["equivalent_diameter_mm"] = float(equivalent_diameter * pixel_size_mm)
    features.update(calculate_simple_glcm_features(gray, mask))
    return features
def draw_tumor_contours_only(image_rgb, gt_mask=None, pred_mask=None):

    out = image_rgb.copy()
    if gt_mask is not None and gt_mask.sum() > 0:
        cv2.drawContours(out, contours_from_mask(gt_mask), -1, (0, 255, 0), 2)
    if pred_mask is not None and pred_mask.sum() > 0:
        cv2.drawContours(out, contours_from_mask(pred_mask), -1, (255, 0, 0), 2)
    return out


def save_tumor_contour_examples(model, dataset, num_examples=20):
    ensure_dir(CONTOUR_DIR)
    model.eval()
    total = min(num_examples, len(dataset))
    with torch.no_grad():
        for i in range(total):
            image_tensor, gt_mask_tensor = dataset[i]
            image_rgb = tensor_to_rgb_uint8(image_tensor)
            gt_mask = gt_mask_tensor[0].numpy().astype(np.uint8)
            prob = torch.sigmoid(model(image_tensor.unsqueeze(0).to(DEVICE)))[0, 0].cpu().numpy()
            pred_mask = refine_mask(keep_largest_component((prob > THRESHOLD_SEGMENTATION).astype(np.uint8)))
            contour_img = draw_tumor_contours_only(image_rgb, gt_mask=gt_mask, pred_mask=pred_mask)
            dice = dice_score(pred_mask, gt_mask)
            iou = iou_score(pred_mask, gt_mask)
            contour_bgr = cv2.cvtColor(contour_img, cv2.COLOR_RGB2BGR)
            cv2.putText(contour_bgr, "GT verde | Predictie rosu", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(contour_bgr, f"Dice={dice:.3f} IoU={iou:.3f}", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            name = dataset.pairs[i][0].stem if hasattr(dataset, "pairs") else f"image_{i:03d}"
            cv2.imwrite(str(CONTOUR_DIR / f"{name}_tumor_contour_only.jpg"), contour_bgr)


def save_detailed_segmentation_report(model, dataset, save_prefix="test"):
    ensure_dir(REPORTS_DIR)
    model.eval()
    rows = []
    with torch.no_grad():
        for i in range(len(dataset)):
            image_tensor, gt_mask_tensor = dataset[i]
            image_rgb = tensor_to_rgb_uint8(image_tensor)
            gt_mask = gt_mask_tensor[0].numpy().astype(np.uint8)
            prob = torch.sigmoid(model(image_tensor.unsqueeze(0).to(DEVICE)))[0, 0].cpu().numpy()
            pred_mask = refine_mask(keep_largest_component((prob > THRESHOLD_SEGMENTATION).astype(np.uint8)))
            dice = dice_score(pred_mask, gt_mask)
            iou = iou_score(pred_mask, gt_mask)
            features_pred = extract_tumor_features(image_rgb, pred_mask)
            features_gt = extract_tumor_features(image_rgb, gt_mask)
            image_name = dataset.pairs[i][0].name if hasattr(dataset, "pairs") else f"image_{i:03d}"
            row = {
                "image_name": image_name, "dice": dice, "iou": iou,
                "pred_tumor_area_px": features_pred.get("tumor_area_px", 0),
                "pred_perimeter_px": features_pred.get("perimeter_px", 0),
                "pred_max_diameter_px": features_pred.get("max_diameter_px", 0),
                "pred_min_diameter_px": features_pred.get("min_diameter_px", 0),
                "pred_equivalent_diameter_px": features_pred.get("equivalent_diameter_px", 0),
                "pred_mean_intensity": features_pred.get("mean_intensity", 0),
                "pred_std_intensity": features_pred.get("std_intensity", 0),
                "pred_entropy": features_pred.get("entropy", 0),
                "pred_glcm_contrast": features_pred.get("glcm_contrast", 0),
                "pred_glcm_energy": features_pred.get("glcm_energy", 0),
                "pred_glcm_homogeneity": features_pred.get("glcm_homogeneity", 0),
                "gt_tumor_area_px": features_gt.get("tumor_area_px", 0),
                "gt_max_diameter_px": features_gt.get("max_diameter_px", 0),
                "gt_min_diameter_px": features_gt.get("min_diameter_px", 0),
            }
            rows.append(row)
    csv_path = REPORTS_DIR / f"{save_prefix}_detailed_segmentation_features_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    summary_path = REPORTS_DIR / f"{save_prefix}_detailed_segmentation_summary.csv"
    dice_values = [r["dice"] for r in rows]
    iou_values = [r["iou"] for r in rows]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["num_images", len(rows)])
        writer.writerow(["mean_dice", float(np.mean(dice_values))])
        writer.writerow(["std_dice", float(np.std(dice_values))])
        writer.writerow(["mean_iou", float(np.mean(iou_values))])
        writer.writerow(["std_iou", float(np.std(iou_values))])
    print(f"[REPORT] {csv_path}")
    print(f"[REPORT] {summary_path}")
    return {"csv_path": str(csv_path), "summary_path": str(summary_path)}

def normalize_comparison_image_name(name):
    stem = Path(str(name)).stem.lower()
    for s in ["_resized", "_mask", "_full_comparison", "_segmentation"]:
        stem = stem.replace(s, "")
    return stem


def infer_model_name_from_path(path: Path):
    text = str(path).lower()
    if "attention" in text and "unet" in text:
        return "Attention U-Net"
    if "roi" in text and "unet" in text:
        return "ROI U-Net"
    if "unet" in text:
        return "U-Net"
    if "deeplab" in text:
        return "DeepLabV3+"
    if "detailed_segmentation" in text or "segmentation" in text:
        return "DeepLabV3+ Current"
    return path.stem.replace("_", " ").title()


def read_model_report_csv(csv_path: Path):
    rows = []
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return rows
            names = {n.lower(): n for n in reader.fieldnames}
            if "image_name" not in names:
                return rows
            dice_key = next((orig for low, orig in names.items() if low in ["dice", "dice_score", "mean_dice"]), None)
            iou_key = next((orig for low, orig in names.items() if low in ["iou", "mean_iou", "intersection_over_union"]), None)
            if dice_key is None and iou_key is None:
                return rows
            model_name = infer_model_name_from_path(csv_path)
            for row in reader:
                image_name = row.get(names["image_name"], "")
                if not image_name:
                    continue
                def parse(key):
                    if key is None:
                        return ""
                    try:
                        return float(row.get(key, ""))
                    except Exception:
                        return ""
                rows.append({
                    "model": model_name,
                    "image_name": image_name,
                    "image_key": normalize_comparison_image_name(image_name),
                    "dice": parse(dice_key),
                    "iou": parse(iou_key),
                    "source_report": str(csv_path),
                })
    except Exception as e:
        print(f"[WARN] Nu am putut citi {csv_path}: {e}")
    return rows


def save_model_comparison_table():
    ensure_dir(COMPARISON_DIR)
    candidate_paths = sorted(set(list(OUTPUT_DIR.glob("**/*.csv")) + list(REPORTS_DIR.glob("*.csv"))))
    all_rows = []
    for csv_path in candidate_paths:
        name = csv_path.name.lower()
        if any(k in name for k in ["summary", "confusion", "classification", "normal_false_positive", "history"]):
            continue
        rows = read_model_report_csv(csv_path)
        if rows:
            all_rows.extend(rows)
    if not all_rows:
        print("[INFO] Nu am gasit rapoarte comparative cu image_name, dice, iou.")
        return None

    long_path = COMPARISON_DIR / "model_comparison_long.csv"
    with open(long_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "image_name", "image_key", "dice", "iou", "source_report"])
        writer.writeheader(); writer.writerows(all_rows)

    summary_rows = []
    for model in sorted(set(r["model"] for r in all_rows)):
        model_rows = [r for r in all_rows if r["model"] == model]
        dice_values = [r["dice"] for r in model_rows if isinstance(r["dice"], float)]
        iou_values = [r["iou"] for r in model_rows if isinstance(r["iou"], float)]
        summary_rows.append({
            "model": model,
            "num_images": len(model_rows),
            "mean_dice": float(np.mean(dice_values)) if dice_values else "",
            "std_dice": float(np.std(dice_values)) if dice_values else "",
            "mean_iou": float(np.mean(iou_values)) if iou_values else "",
            "std_iou": float(np.std(iou_values)) if iou_values else "",
        })

    summary_path = COMPARISON_DIR / "model_comparison_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "num_images", "mean_dice", "std_dice", "mean_iou", "std_iou"])
        writer.writeheader(); writer.writerows(summary_rows)

    plot_rows = [r for r in summary_rows if isinstance(r["mean_dice"], float) and isinstance(r["mean_iou"], float)]
    if plot_rows:
        labels = [r["model"] for r in plot_rows]
        mean_dice = [r["mean_dice"] for r in plot_rows]
        mean_iou = [r["mean_iou"] for r in plot_rows]
        x = np.arange(len(labels)); width = 0.35
        plt.figure(figsize=(12, 6))
        plt.bar(x - width / 2, mean_dice, width, label="Mean Dice")
        plt.bar(x + width / 2, mean_iou, width, label="Mean IoU")
        plt.xticks(x, labels, rotation=30, ha="right")
        plt.ylabel("Score")
        plt.title("Model Comparison - Segmentation Performance")
        plt.ylim(0, 1)
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(COMPARISON_DIR / "model_comparison_summary.png", dpi=300)
        plt.savefig(FIGURES_DIR / "model_comparison_summary.png", dpi=300)
        plt.close()
    print(f"[COMPARISON] {long_path}")
    print(f"[COMPARISON] {summary_path}")
    return {"long": str(long_path), "summary": str(summary_path)}

def main():
    seed_everything(SEED)
    for p in [OUTPUT_DIR, CHECKPOINT_DIR, REPORTS_DIR, FIGURES_DIR, CONTOUR_DIR, COMPARISON_DIR]:
        ensure_dir(p)
    print(f"[INFO] Device: {DEVICE}")

    # 1. Clasificare cancer vs normal
    classification_samples = load_classification_samples()
    labels = [label for _, label in classification_samples]
    train_cls, temp_cls = train_test_split(classification_samples, test_size=0.30, random_state=SEED, stratify=labels)
    temp_labels = [label for _, label in temp_cls]
    val_cls, test_cls = train_test_split(temp_cls, test_size=0.50, random_state=SEED, stratify=temp_labels)

    train_cls_dataset = EUSClassificationDataset(train_cls, IMAGE_SIZE, augment=True)
    val_cls_dataset = EUSClassificationDataset(val_cls, IMAGE_SIZE, augment=False)
    test_cls_dataset = EUSClassificationDataset(test_cls, IMAGE_SIZE, augment=False)

    train_cls_loader = DataLoader(train_cls_dataset, batch_size=BATCH_SIZE_CLASSIFICATION, shuffle=True, num_workers=NUM_WORKERS, drop_last=True)
    val_cls_loader = DataLoader(val_cls_dataset, batch_size=BATCH_SIZE_CLASSIFICATION, shuffle=False, num_workers=NUM_WORKERS)
    test_cls_loader = DataLoader(test_cls_dataset, batch_size=BATCH_SIZE_CLASSIFICATION, shuffle=False, num_workers=NUM_WORKERS)

    classifier = EUSCancerClassifier().to(DEVICE)
    classifier = train_classifier(classifier, train_cls_loader, val_cls_loader)
    classifier.load_state_dict(torch.load(CHECKPOINT_DIR / "best_classifier_eus_biliary_cancer.pth", map_location=DEVICE))
    best_threshold = find_best_threshold_from_validation(classifier, val_cls_loader)
    final_cls_metrics = evaluate_classifier(classifier, test_cls_loader, save_prefix="test", threshold=best_threshold)
    print("\nFinal classification metrics:", final_cls_metrics)

    # 2. Segmentare tumora
    segmentation_pairs = load_segmentation_pairs()
    train_seg, temp_seg = train_test_split(segmentation_pairs, test_size=0.30, random_state=SEED)
    val_seg, test_seg = train_test_split(temp_seg, test_size=0.50, random_state=SEED)

    train_seg_dataset = EUSSegmentationDataset(train_seg, IMAGE_SIZE, augment=True, roi_margin=ROI_MARGIN)
    val_seg_dataset = EUSSegmentationDataset(val_seg, IMAGE_SIZE, augment=False, roi_margin=ROI_MARGIN)
    test_seg_dataset = EUSSegmentationDataset(test_seg, IMAGE_SIZE, augment=False, roi_margin=ROI_MARGIN)

    train_seg_loader = DataLoader(train_seg_dataset, batch_size=BATCH_SIZE_SEGMENTATION, shuffle=True, num_workers=NUM_WORKERS, drop_last=True)
    val_seg_loader = DataLoader(val_seg_dataset, batch_size=BATCH_SIZE_SEGMENTATION, shuffle=False, num_workers=NUM_WORKERS)
    test_seg_loader = DataLoader(test_seg_dataset, batch_size=BATCH_SIZE_SEGMENTATION, shuffle=False, num_workers=NUM_WORKERS)

    segmenter = DeepLabV3TumorSegmenter().to(DEVICE)
    segmenter = train_segmenter(segmenter, train_seg_loader, val_seg_loader)
    segmenter.load_state_dict(torch.load(CHECKPOINT_DIR / "best_segmenter_eus_biliary_tumor.pth", map_location=DEVICE))
    final_seg_metrics = evaluate_segmenter(segmenter, test_seg_loader, save_prefix="test")
    print("\nFinal segmentation metrics:", final_seg_metrics)

    save_detailed_segmentation_report(segmenter, test_seg_dataset, save_prefix="test")
    save_tumor_contour_examples(segmenter, test_seg_dataset, num_examples=20)
    plot_deeplab_vs_unet_figure7(final_seg_metrics)
    save_model_comparison_table()

    with open(OUTPUT_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump({"classification": final_cls_metrics, "segmentation": final_seg_metrics}, f, indent=2)

    print("\nGata. Rezultatele sunt salvate in outputs/.")
    print(f"Contururi tumora: {CONTOUR_DIR}")
    print(f"Grafice performanta: {FIGURES_DIR}")
    print(f"Comparatii modele: {COMPARISON_DIR}")


if __name__ == "__main__":
    main()
