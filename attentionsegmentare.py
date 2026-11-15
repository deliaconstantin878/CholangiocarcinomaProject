

from pathlib import Path

import argparse, csv, math, random

import cv2

import matplotlib.pyplot as plt

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

from PIL import Image

from sklearn.model_selection import train_test_split

from torch.utils.data import Dataset, DataLoader


IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# SECȚIUNE: părți cu implementare asistată de AI
# AttentionGate, semantic_metrics, calculate_glcm și generarea rapoartelor au fost ajustate cu sprijin AI.


def seed_everything(seed=42):

    random.seed(seed); np.random.seed(seed)

    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True


def ensure_dir(path: Path):

    path.mkdir(parents=True, exist_ok=True)


def list_images(folder: Path):

    if not folder.exists():

        raise FileNotFoundError(f'Folderul nu exista: {folder}')

    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])


def norm_image_name(name: str):

    return Path(name).stem.lower().replace('_resized', '')


def norm_mask_name(name: str):

    stem = Path(name).stem.lower().replace('_resized', '')

    if stem.endswith('_mask'):

        stem = stem[:-5]

    return stem


def build_mask_index(mask_dir: Path):

    idx = {}

    for p in list_images(mask_dir):

        idx.setdefault(norm_mask_name(p.name), []).append(p)

    return idx


def find_mask_for_image(img_path: Path, mask_index: dict):

    key = norm_image_name(img_path.name)

    if key in mask_index:

        return sorted(mask_index[key])[0]

    candidates = []

    for k, paths in mask_index.items():

        if k.startswith(key) or key.startswith(k):

            candidates.extend(paths)

    return sorted(candidates)[0] if candidates else None


def apply_eus_preprocessing(image_rgb):

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    gray = cv2.medianBlur(gray, 3)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    gray = clahe.apply(gray)

    gray = cv2.bilateralFilter(gray, d=5, sigmaColor=45, sigmaSpace=45)

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def get_bbox_from_mask(mask, margin=50):

    ys, xs = np.where(mask > 0)

    if len(xs) == 0 or len(ys) == 0:

        return None

    x1 = max(0, int(xs.min()) - margin)

    y1 = max(0, int(ys.min()) - margin)

    x2 = min(mask.shape[1], int(xs.max()) + margin + 1)

    y2 = min(mask.shape[0], int(ys.max()) + margin + 1)

    return x1, y1, x2, y2


def crop_by_bbox(image, mask, bbox):

    x1, y1, x2, y2 = bbox

    return image[y1:y2, x1:x2], mask[y1:y2, x1:x2]


def random_rotate_scale(image, mask):

    h, w = image.shape[:2]

    angle = random.uniform(-12, 12)

    scale = random.uniform(0.9, 1.1)

    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)

    image = cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    mask = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    return image, mask


def tensor_to_rgb_uint8(t):

    img = t.detach().cpu().numpy().transpose(1, 2, 0)

    return np.clip(img * 255, 0, 255).astype(np.uint8)


class EUSSegDataset(Dataset):

    def __init__(self, pairs, image_size=384, augment=False, roi_margin=50):

        self.pairs = pairs

        self.image_size = image_size

        self.augment = augment

        self.roi_margin = roi_margin


    def __len__(self):

        return len(self.pairs)


    def __getitem__(self, idx):

        img_path, mask_path = self.pairs[idx]

        image = np.array(Image.open(img_path).convert('RGB'))

        mask = np.array(Image.open(mask_path).convert('L'))

        mask = (mask > 127).astype(np.uint8)


        bbox = get_bbox_from_mask(mask, self.roi_margin)

        if bbox is not None:

            image, mask = crop_by_bbox(image, mask, bbox)


        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)

        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        image = apply_eus_preprocessing(image)


        if self.augment:

            if random.random() < 0.5:

                image = np.fliplr(image).copy(); mask = np.fliplr(mask).copy()

            if random.random() < 0.5:

                image, mask = random_rotate_scale(image, mask)

            if random.random() < 0.35:

                alpha = random.uniform(0.85, 1.15); beta = random.uniform(-10, 10)

                image = np.clip(image * alpha + beta, 0, 255).astype(np.uint8)

            if random.random() < 0.20:

                noise = np.random.normal(0, 4, image.shape).astype(np.float32)

                image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


        image = image.astype(np.float32) / 255.0

        image = np.transpose(image, (2, 0, 1))

        return torch.tensor(image, dtype=torch.float32), torch.tensor(mask[None], dtype=torch.float32)


class DoubleConv(nn.Module):

    def __init__(self, in_ch, out_ch):

        super().__init__()

        self.net = nn.Sequential(

            nn.Conv2d(in_ch, out_ch, 3, padding=1),

            nn.BatchNorm2d(out_ch),

            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch, out_ch, 3, padding=1),

            nn.BatchNorm2d(out_ch),

            nn.ReLU(inplace=True),

        )


    def forward(self, x):

        return self.net(x)


# implementare asistată de AI
class AttentionGate(nn.Module):

    def __init__(self, gate_channels, skip_channels, inter_channels):

        super().__init__()

        self.gate_conv = nn.Sequential(nn.Conv2d(gate_channels, inter_channels, 1), nn.BatchNorm2d(inter_channels))

        self.skip_conv = nn.Sequential(nn.Conv2d(skip_channels, inter_channels, 1), nn.BatchNorm2d(inter_channels))

        self.psi = nn.Sequential(nn.Conv2d(inter_channels, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

        self.relu = nn.ReLU(inplace=True)


    def forward(self, gate, skip):

        if gate.shape[2:] != skip.shape[2:]:

            gate = F.interpolate(gate, size=skip.shape[2:], mode='bilinear', align_corners=False)

        attention = self.relu(self.gate_conv(gate) + self.skip_conv(skip))

        attention = self.psi(attention)

        return skip * attention


class AttentionUNet(nn.Module):

    def __init__(self, in_channels=3, out_channels=1, features=(32, 64, 128, 256)):

        super().__init__()

        self.downs = nn.ModuleList()

        self.pool = nn.MaxPool2d(2, 2)


        ch = in_channels

        for f in features:

            self.downs.append(DoubleConv(ch, f))

            ch = f


        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        self.up_transpose = nn.ModuleList()

        self.attention = nn.ModuleList()

        self.up_conv = nn.ModuleList()


        dec_ch = features[-1] * 2

        for f in reversed(features):

            self.up_transpose.append(nn.ConvTranspose2d(dec_ch, f, kernel_size=2, stride=2))

            self.attention.append(AttentionGate(f, f, max(f // 2, 1)))

            self.up_conv.append(DoubleConv(f * 2, f))

            dec_ch = f


        self.final_conv = nn.Conv2d(features[0], out_channels, 1)


    def forward(self, x):

        skips = []

        for down in self.downs:

            x = down(x)

            skips.append(x)

            x = self.pool(x)


        x = self.bottleneck(x)

        skips = skips[::-1]


        for i in range(len(self.up_transpose)):

            x = self.up_transpose[i](x)

            skip = skips[i]

            if x.shape[2:] != skip.shape[2:]:

                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

            skip = self.attention[i](x, skip)

            x = torch.cat([skip, x], dim=1)

            x = self.up_conv[i](x)


        return self.final_conv(x)


class ComboLoss(nn.Module):

    def __init__(self, pos_weight=1.5, alpha=0.7, beta=0.3):

        super().__init__()

        self.register_buffer('pos_weight', torch.tensor([pos_weight], dtype=torch.float32))

        self.alpha = alpha

        self.beta = beta


    def forward(self, logits, targets):

        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)

        probs = torch.sigmoid(logits)

        tp = (probs * targets).sum(dim=(1, 2, 3))

        fp = (probs * (1 - targets)).sum(dim=(1, 2, 3))

        fn = ((1 - probs) * targets).sum(dim=(1, 2, 3))

        tversky = (tp + 1e-7) / (tp + self.alpha * fp + self.beta * fn + 1e-7)

        area_loss = torch.abs(probs.mean() - targets.mean())

        return bce + (1 - tversky.mean()) + 0.3 * area_loss


def dice_score(pred, gt, eps=1e-7):

    pred = pred.astype(np.float32); gt = gt.astype(np.float32)

    inter = (pred * gt).sum()

    return float((2 * inter + eps) / (pred.sum() + gt.sum() + eps))


def iou_score(pred, gt, eps=1e-7):

    pred = pred.astype(np.float32); gt = gt.astype(np.float32)

    inter = (pred * gt).sum()

    union = pred.sum() + gt.sum() - inter

    return float((inter + eps) / (union + eps))


def keep_largest_component(mask):

    mask = mask.astype(np.uint8)

    if mask.sum() == 0:

        return mask

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    if n <= 1:

        return mask

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    return (labels == largest).astype(np.uint8)


def refine_mask(mask):

    if mask.sum() == 0:

        return mask.astype(np.uint8)

    k3 = np.ones((3, 3), np.uint8); k5 = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k5, iterations=1)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3, iterations=1)

    return keep_largest_component(mask)


def contours_from_mask(mask, min_area=15):

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    return [c for c in contours if cv2.contourArea(c) >= min_area]


def boundary_f1_score(pred, gt):

    pred = pred.astype(np.uint8); gt = gt.astype(np.uint8)

    if pred.sum() == 0 and gt.sum() == 0:

        return 1.0

    if pred.sum() == 0 or gt.sum() == 0:

        return 0.0

    h, w = gt.shape

    radius = max(1, int(round(0.01 * np.sqrt(h * h + w * w))))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


    def boundary(mask):

        eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)

        return (mask - eroded).clip(0, 1).astype(np.uint8)


    pb = boundary(pred); gb = boundary(gt)

    precision = (pb & cv2.dilate(gb, kernel)).sum() / (pb.sum() + 1e-7)

    recall = (gb & cv2.dilate(pb, kernel)).sum() / (gb.sum() + 1e-7)

    return float((2 * precision * recall) / (precision + recall + 1e-7))


def semantic_metrics(preds, gts):

    total_correct = 0.0; total_pixels = 0.0

    class_inter = np.zeros(2); class_union = np.zeros(2); class_gt = np.zeros(2); class_correct = np.zeros(2)

    dices, ious, bfs = [], [], []


    for pred, gt in zip(preds, gts):

        pred = pred.astype(np.uint8); gt = gt.astype(np.uint8)

        total_correct += (pred == gt).sum(); total_pixels += gt.size


        for c in [0, 1]:

            p = pred == c; g = gt == c

            class_inter[c] += (p & g).sum()

            class_union[c] += (p | g).sum()

            class_gt[c] += g.sum()

            class_correct[c] += (p & g).sum()


        dices.append(dice_score(pred, gt))

        ious.append(iou_score(pred, gt))

        bfs.append(boundary_f1_score(pred, gt))


    class_acc = class_correct / (class_gt + 1e-7)

    class_iou = class_inter / (class_union + 1e-7)

    weights = class_gt / (class_gt.sum() + 1e-7)


    return {

        'dice': float(np.mean(dices)),

        'iou': float(np.mean(ious)),

        'global_accuracy': float(total_correct / (total_pixels + 1e-7)),

        'mean_accuracy': float(np.mean(class_acc)),

        'mean_iou': float(np.mean(class_iou)),

        'weighted_iou': float(np.sum(weights * class_iou)),

        'mean_bf_score': float(np.mean(bfs)),

    }


def calculate_entropy(values):

    if values.size == 0:

        return 0.0

    hist, _ = np.histogram(values, bins=256, range=(0, 255), density=True)

    hist = hist[hist > 0]

    return float(-np.sum(hist * np.log2(hist + 1e-12)))


def calculate_glcm(gray, mask):

    if gray[mask > 0].size < 10:

        return {'glcm_contrast': 0.0, 'glcm_energy': 0.0, 'glcm_homogeneity': 0.0}


    gray_q = (gray / 16).astype(np.uint8)

    glcm = np.zeros((16, 16), dtype=np.float64)


    ys, xs = np.where(mask > 0)

    for y, x in zip(ys, xs):

        if x + 1 < gray.shape[1] and mask[y, x + 1] > 0:

            i, j = int(gray_q[y, x]), int(gray_q[y, x + 1])

            glcm[i, j] += 1; glcm[j, i] += 1


    if glcm.sum() == 0:

        return {'glcm_contrast': 0.0, 'glcm_energy': 0.0, 'glcm_homogeneity': 0.0}


    glcm = glcm / glcm.sum()

    i_idx, j_idx = np.indices((16, 16))

    return {

        'glcm_contrast': float(np.sum(((i_idx - j_idx) ** 2) * glcm)),

        'glcm_energy': float(np.sum(glcm ** 2)),

        'glcm_homogeneity': float(np.sum(glcm / (1 + np.abs(i_idx - j_idx)))),

    }


def tumor_features(image_rgb, mask):

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    mask = mask.astype(np.uint8)

    area = int(mask.sum())

    base = {

        'tumor_area_px': 0, 'perimeter_px': 0.0, 'max_diameter_px': 0.0,

        'min_diameter_px': 0.0, 'equivalent_diameter_px': 0.0,

        'mean_intensity': 0.0, 'std_intensity': 0.0, 'entropy': 0.0,

        'glcm_contrast': 0.0, 'glcm_energy': 0.0, 'glcm_homogeneity': 0.0,

    }

    if area == 0:

        return base


    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    contour = max(contours, key=cv2.contourArea) if contours else None


    if contour is not None:

        rect = cv2.minAreaRect(contour)

        w, h = rect[1]

        perimeter = float(cv2.arcLength(contour, True))

        max_diameter = float(max(w, h)); min_diameter = float(min(w, h))

    else:

        perimeter = max_diameter = min_diameter = 0.0


    roi = gray[mask > 0]

    out = {

        'tumor_area_px': area,

        'perimeter_px': perimeter,

        'max_diameter_px': max_diameter,

        'min_diameter_px': min_diameter,

        'equivalent_diameter_px': float(math.sqrt(4 * area / math.pi)),

        'mean_intensity': float(np.mean(roi)),

        'std_intensity': float(np.std(roi)),

        'entropy': calculate_entropy(roi),

    }

    out.update(calculate_glcm(gray, mask))

    return out


def evaluate_model(model, loader):

    model.eval()

    preds_all, gts_all = [], []


    with torch.no_grad():

        for images, masks in loader:

            logits = model(images.to(DEVICE))

            probs = torch.sigmoid(logits).cpu().numpy()

            masks_np = masks.numpy()


            for prob, gt in zip(probs, masks_np):

                pred = refine_mask(keep_largest_component((prob[0] > 0.5).astype(np.uint8)))

                preds_all.append(pred)

                gts_all.append(gt[0].astype(np.uint8))


    return semantic_metrics(preds_all, gts_all)


def save_history(history, reports_dir, figures_dir):

    ensure_dir(reports_dir); ensure_dir(figures_dir)


    with open(reports_dir / 'attention_unet_history.csv', 'w', newline='', encoding='utf-8') as f:

        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))

        writer.writeheader(); writer.writerows(history)


    epochs = [r['epoch'] for r in history]

    plt.figure(figsize=(7, 5))

    plt.plot(epochs, [r['dice'] for r in history], marker='o', label='Dice')

    plt.plot(epochs, [r['iou'] for r in history], marker='o', label='IoU')

    plt.xlabel('Epochs'); plt.ylabel('Score')

    plt.title('Attention U-Net - Dice si IoU pe epoci')

    plt.ylim(0, 1.05); plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()

    plt.savefig(figures_dir / 'attention_unet_dice_iou_epochs.png', dpi=300)

    plt.close()


    plt.figure(figsize=(7, 5))

    plt.plot(epochs, [r['loss'] for r in history], marker='o')

    plt.xlabel('Epochs'); plt.ylabel('Loss')

    plt.title('Attention U-Net - Loss pe epoci')

    plt.grid(alpha=0.3); plt.tight_layout()

    plt.savefig(figures_dir / 'attention_unet_loss_epochs.png', dpi=300)

    plt.close()


def save_contours_and_report(model, dataset, out_dir):

    reports_dir = out_dir / 'reports'

    contour_dir = out_dir / 'tumor_contours_only'

    ensure_dir(reports_dir); ensure_dir(contour_dir)


    model.eval()

    rows = []


    with torch.no_grad():

        for i in range(len(dataset)):

            image_tensor, gt_tensor = dataset[i]

            image_rgb = tensor_to_rgb_uint8(image_tensor)

            gt = gt_tensor[0].numpy().astype(np.uint8)


            prob = torch.sigmoid(model(image_tensor.unsqueeze(0).to(DEVICE)))[0, 0].cpu().numpy()

            pred = refine_mask(keep_largest_component((prob > 0.5).astype(np.uint8)))


            dice = dice_score(pred, gt); iou = iou_score(pred, gt)

            fp = tumor_features(image_rgb, pred)

            fg = tumor_features(image_rgb, gt)

            image_name = dataset.pairs[i][0].name


            row = {

                'model': 'Attention U-Net', 'image_name': image_name, 'dice': dice, 'iou': iou,

                'pred_tumor_area_px': fp['tumor_area_px'],

                'pred_perimeter_px': fp['perimeter_px'],

                'pred_max_diameter_px': fp['max_diameter_px'],

                'pred_min_diameter_px': fp['min_diameter_px'],

                'pred_equivalent_diameter_px': fp['equivalent_diameter_px'],

                'pred_mean_intensity': fp['mean_intensity'],

                'pred_std_intensity': fp['std_intensity'],

                'pred_entropy': fp['entropy'],

                'pred_glcm_contrast': fp['glcm_contrast'],

                'pred_glcm_energy': fp['glcm_energy'],

                'pred_glcm_homogeneity': fp['glcm_homogeneity'],

                'gt_tumor_area_px': fg['tumor_area_px'],

                'gt_max_diameter_px': fg['max_diameter_px'],

                'gt_min_diameter_px': fg['min_diameter_px'],

            }

            rows.append(row)


            if i < 20:

                vis = image_rgb.copy()

                cv2.drawContours(vis, contours_from_mask(gt), -1, (0, 255, 0), 2)

                cv2.drawContours(vis, contours_from_mask(pred), -1, (255, 0, 0), 2)

                vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)

                cv2.putText(vis_bgr, 'GT verde | Predictie rosu', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                cv2.putText(vis_bgr, f'Dice={dice:.3f} IoU={iou:.3f}', (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                cv2.imwrite(str(contour_dir / f'{Path(image_name).stem}_attention_unet_contour.jpg'), vis_bgr)


    with open(reports_dir / 'attention_unet_detailed_segmentation_features_report.csv', 'w', newline='', encoding='utf-8') as f:

        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))

        writer.writeheader(); writer.writerows(rows)


    dice_values = [r['dice'] for r in rows]

    iou_values = [r['iou'] for r in rows]


    with open(reports_dir / 'attention_unet_segmentation_summary.csv', 'w', newline='', encoding='utf-8') as f:

        writer = csv.writer(f)

        writer.writerow(['metric', 'value'])

        writer.writerow(['model', 'Attention U-Net'])

        writer.writerow(['num_images', len(rows)])

        writer.writerow(['mean_dice', float(np.mean(dice_values))])

        writer.writerow(['std_dice', float(np.std(dice_values))])

        writer.writerow(['mean_iou', float(np.mean(iou_values))])

        writer.writerow(['std_iou', float(np.std(iou_values))])


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument('--data_dir', default='data')

    parser.add_argument('--output_dir', default='outputs_attention_unet')

    parser.add_argument('--epochs', type=int, default=20)

    parser.add_argument('--image_size', type=int, default=384)

    parser.add_argument('--batch_size', type=int, default=2)

    parser.add_argument('--lr', type=float, default=1e-4)

    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--roi_margin', type=int, default=50)

    args = parser.parse_args()


    seed_everything(args.seed)


    data_dir = Path(args.data_dir)

    cancer_dir = data_dir / 'Cancer_EUS_images'

    masks_dir = data_dir / 'Cancer_EUS_masks'


    out_dir = Path(args.output_dir)

    ckpt_dir = out_dir / 'checkpoints'

    reports_dir = out_dir / 'reports'

    figures_dir = out_dir / 'figures'

    for p in [out_dir, ckpt_dir, reports_dir, figures_dir]:

        ensure_dir(p)


    print(f'[INFO] Device: {DEVICE}')


    cancer_images = list_images(cancer_dir)

    mask_index = build_mask_index(masks_dir)


    pairs = []

    for img in cancer_images:

        mask = find_mask_for_image(img, mask_index)

        if mask is not None:

            pairs.append((img, mask))

        else:

            print(f'[WARN] Nu exista masca pentru: {img.name}')


    print(f'[DATA] Perechi imagine-masca: {len(pairs)}')


    train_p, temp_p = train_test_split(pairs, test_size=0.30, random_state=args.seed)

    val_p, test_p = train_test_split(temp_p, test_size=0.50, random_state=args.seed)


    train_ds = EUSSegDataset(train_p, args.image_size, augment=True, roi_margin=args.roi_margin)

    val_ds = EUSSegDataset(val_p, args.image_size, augment=False, roi_margin=args.roi_margin)

    test_ds = EUSSegDataset(test_p, args.image_size, augment=False, roi_margin=args.roi_margin)


    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)


    model = AttentionUNet().to(DEVICE)

    criterion = ComboLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)


    best_dice = -1.0

    history = []


    for epoch in range(1, args.epochs + 1):

        model.train()

        losses = []


        for images, masks in train_loader:

            images, masks = images.to(DEVICE), masks.to(DEVICE)

            optimizer.zero_grad()

            logits = model(images)

            loss = criterion(logits, masks)

            loss.backward()

            optimizer.step()

            losses.append(loss.item())


        metrics = evaluate_model(model, val_loader)

        row = {'epoch': epoch, 'loss': float(np.mean(losses)), **metrics}

        history.append(row)


        print(f"[ATTENTION U-NET] {epoch}/{args.epochs} loss={row['loss']:.4f} dice={row['dice']:.4f} iou={row['iou']:.4f}")


        if metrics['dice'] > best_dice:

            best_dice = metrics['dice']

            torch.save(model.state_dict(), ckpt_dir / 'best_attention_unet.pth')


    model.load_state_dict(torch.load(ckpt_dir / 'best_attention_unet.pth', map_location=DEVICE))

    test_metrics = evaluate_model(model, test_loader)


    with open(reports_dir / 'attention_unet_test_metrics.csv', 'w', newline='', encoding='utf-8') as f:

        writer = csv.writer(f)

        writer.writerow(['metric', 'value'])

        for k, v in test_metrics.items():

            writer.writerow([k, v])


    save_history(history, reports_dir, figures_dir)

    save_contours_and_report(model, test_ds, out_dir)


    print('\n[GATA] Attention U-Net terminat.')

    print(f'Metrici test: {test_metrics}')

    print(f'Rezultate: {out_dir}')


if __name__ == '__main__':

    main()

