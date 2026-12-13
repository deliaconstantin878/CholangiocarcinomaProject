# Cholangiocarcinoma Classification and Tumor Segmentation

An academic computer vision project exploring deep learning methods for the classification and segmentation of cholangiocarcinoma in endoscopic ultrasound (EUS) images.

The project implements a binary image classifier and several semantic segmentation architectures in PyTorch. It combines ultrasound image preprocessing, supervised model training, quantitative evaluation, tumor contour visualization and morphological and texture feature extraction.

## Project objectives

- Classify EUS images into cancer and normal categories.
- Segment annotated tumor regions at pixel level.
- Explore U-Net, Attention U-Net and DeepLabV3 architectures, including pretrained and randomly initialized DeepLabV3 variants.
- Evaluate segmentation quality using overlap, pixel accuracy and boundary metrics.
- Extract quantitative features from predicted tumor regions and compare them with ground-truth annotations.
- Generate performance plots, CSV reports and visual comparisons of predicted and annotated contours.

## Implemented models

| Model | Task | Implementation |
| --- | --- | --- |
| ResNet18 | Binary classification | ImageNet-pretrained backbone when available, with a two-class output layer. |
| U-Net | Binary segmentation | Custom encoder-decoder with skip connections and convolutional blocks. |
| Attention U-Net | Binary segmentation | U-Net with attention gates that weight encoder features before decoder fusion. |
| DeepLabV3-ResNet50 | Binary segmentation | Torchvision model with pretrained weights when available and a single-channel segmentation head. |
| DeepLabV3-ResNet50 (from scratch) | Binary segmentation | Model and backbone initialized without pretrained weights. |

## Processing pipeline

```mermaid
flowchart TD
    A[EUS images and annotations] --> B[Image loading and pairing]
    B --> C[Preprocessing and normalization]
    C --> D[ResNet18 classification]
    B --> E[Mask-guided ROI extraction]
    E --> F[Resize and preprocess ROI]
    F --> G[Segmentation model]
    D --> H[Classification metrics]
    G --> I[Binary mask and morphological refinement]
    I --> J[Segmentation metrics]
    I --> K[Tumor feature extraction and contour visualization]
    H --> L[Reports and performance plots]
    J --> L
    K --> L
```

### Image preprocessing and augmentation

- Match tumor images to corresponding binary annotation masks using normalized filenames.
- Convert images to grayscale and apply Gaussian and median filtering.
- Enhance local contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).
- Apply bilateral filtering and normalize pixel values to the range [0, 1].
- Extract a region of interest (ROI) from the ground-truth tumor mask, with a configurable margin (50 pixels by default), for segmentation experiments.
- Resize images and masks to the model's configured input resolution.
- Apply training-only augmentation: horizontal flips, rotation, scaling, brightness/contrast changes and Gaussian noise, depending on the task. The combined pipeline also implements elastic deformation for segmentation.

### Training configuration

The scripts use an approximately 70% training, 15% validation and 15% testing split, with a default random seed of 42. The classification split is stratified by class. Models are trained using Adam, with CUDA acceleration when available and CPU execution otherwise.

| Model | Image size | Epochs | Batch size | Learning rate |
| --- | --- | ---: | ---: | ---: |
| ResNet18 classifier | 384 × 384 | 25 | 8 | 1e-4 |
| DeepLabV3 (pretrained when available) | 384 × 384 | 40 | 2 | 5e-5 |
| U-Net | 384 × 384 | 20 | 2 | 1e-4 |
| Attention U-Net | 384 × 384 | 20 | 2 | 1e-4 |
| DeepLabV3 (from scratch) | 256 × 256 | 20 | 4 | 1e-4 |

These are the default settings in the supplied scripts. The segmentation loss combines weighted binary cross-entropy, Tversky loss and an area-consistency penalty. The best segmentation checkpoint is selected by validation Dice score; the classifier checkpoint is selected by validation ROC-AUC.

### Mask post-processing

Segmentation logits are converted to probabilities with a sigmoid function and thresholded at 0.5. Morphological closing and opening, together with largest-connected-component filtering, are used to refine the resulting binary masks.

## Evaluation and tumor analysis

**Classification metrics:** accuracy, precision, sensitivity (recall), specificity, confusion matrix and ROC-AUC.

**Segmentation metrics:** Dice coefficient, Intersection over Union (IoU), global pixel accuracy, mean class accuracy, mean IoU, weighted IoU and boundary F1 score, as implemented in the standalone segmentation experiments.

**Tumor features:**

- Geometry: pixel area, perimeter, maximum and minimum dimensions of the minimum-area bounding rectangle, and equivalent diameter.
- Intensity: mean, standard deviation and entropy.
- Texture: GLCM (Gray-Level Co-occurrence Matrix) contrast, energy and homogeneity.

The scripts export per-image measurements and compare selected predicted features with ground-truth measurements. Pixel-based measurements refer to the processed ROI grid, not directly to physical tumor dimensions. Physical measurements require appropriate spatial calibration, including the effect of resizing.

## Technologies

Python · PyTorch · Torchvision · OpenCV · NumPy · Pillow · scikit-learn · Matplotlib

## Repository structure

```text
CholangiocarcinomaProject/
├── attentionsegmentare.py          # Attention U-Net
├── project/
│   ├── deepsegmentare.py           # DeepLabV3 from scratch
│   ├── segmentare_tumoare.py       # ResNet18 and DeepLabV3 pipeline
│   └── unetsegmentare.py           # U-Net
├── tabelescript.py
├── .gitignore
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/deliaconstantin878/CholangiocarcinomaProject.git
cd CholangiocarcinomaProject
```

### 2. Install dependencies

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the libraries used by the four documented training scripts:

```bash
python -m pip install torch torchvision opencv-python numpy pillow scikit-learn matplotlib
```

For GPU training, use a PyTorch installation compatible with your CUDA environment. Pretrained weights may require an internet connection on the first run.

### 3. Prepare the dataset

Place an authorized local dataset in the following structure:

```text
project/data/
├── Cancer_EUS_images/
├── Cancer_EUS_masks/
└── Normal_EUS_images/
```

The cancer images and masks are required for segmentation. Normal images are additionally required by the classification pipeline. Annotation masks are binarized at an intensity threshold of 127; make sure image and mask filenames match the script's naming conventions.

Medical images, annotation masks, generated patient-level reports and trained model checkpoints are not included in the public repository. Use only data that you are authorized to access and process.

### 4. Train and evaluate the models

Run Attention U-Net from the repository root:

```bash
python attentionsegmentare.py --data_dir project/data
```

Run the remaining experiments from the `project` directory:

```bash
cd project
python unetsegmentare.py
python deepsegmentare.py
python segmentare_tumoare.py
```

The standalone segmentation scripts accept configurable arguments such as `--data_dir`, `--output_dir`, `--epochs`, `--image_size`, `--batch_size`, `--lr`, `--seed` and `--roi_margin`. The combined classification and segmentation pipeline uses configuration constants defined in its source file.

## Generated results

Each training run generates local output files, which may include:

- Best-model checkpoints (`.pth`).
- Training history and test metrics (`.csv`).
- Dice, IoU and loss curves.
- ROC curves and confusion matrices for classification.
- Tumor contour overlays comparing ground truth (green) and prediction (red).
- Detailed tumor feature reports and segmentation summaries.
- Model comparison tables and plots in the combined pipeline.

Numeric performance results are not reported here because the measured test reports are not included. The combined pipeline also contains a reference comparison plot with hard-coded/fallback values; these must not be interpreted as measured experimental results. Its comparison labels use `DeepLabV3+`, although the implemented Torchvision architecture is DeepLabV3.

## Limitations and future work

- **Mask-guided evaluation:** segmentation crops are derived from ground-truth masks, including during validation and testing. The current experiments therefore measure segmentation within a known ROI, not fully automatic tumor localization on unseen, unannotated images.
- **Data splitting:** the current splits are image-level. If multiple images come from the same patient, patient-level splitting is needed to prevent information leakage.
- **Model comparison:** a fair comparison requires identical held-out cases and clearly documented preprocessing, training settings and measured metrics.
- **Clinical validation:** the project is an academic research prototype and is not intended for clinical diagnosis or medical decision-making.

Future improvements include annotation-independent ROI localization, patient-level validation and evaluation on independent datasets.

## Acknowledgments

The Attention U-Net and DeepLabV3-from-scratch source files explicitly acknowledge AI-assisted adjustments to selected model components, semantic metrics, GLCM calculations and report generation.
