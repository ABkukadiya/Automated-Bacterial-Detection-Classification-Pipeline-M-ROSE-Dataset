# Automated Bacterial Detection & Classification in Clinical Gram-Stain Slides (M-ROSE)

A two-stage deep learning pipeline that finds individual bacteria in raw, full-resolution clinical microscope slides and classifies each one by Gram stain and shape, producing a slide-level pathogen report.

**MSc Artificial Intelligence & Data Science dissertation**, University of East London (2026). Supervisor: Prof. Md Atiqur Rahman Ahad.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ABkukadiya/Automated-Bacterial-Detection-Classification-Pipeline-M-ROSE-Dataset/blob/main/M_Rose_Project.ipynb)

![Full-slide detections: 787 bacteria found on one raw clinical slide](assets/full_slide_detections.jpg)

## Why this matters

Microbiological Rapid On-Site Evaluation (M-ROSE) gives clinicians an early read on the bacteria causing a respiratory infection by examining Gram-stained smears under a microscope. Reading a slide still needs a trained microbiologist and is slow, subjective and hard to scale. This project tests whether deep learning can take on part of that work, directly from raw slides with no manual cropping.

## Results at a glance

| What | Result |
| --- | --- |
| Four-class classification (held-out validation set, 1,725 cells) | **92.6% accuracy, 0.905 macro F1** |
| Recall across all four classes, despite a 5:1 class imbalance | **0.91 – 0.93** |
| Segmentation quality (mean IoU of predicted vs true masks)* | **0.93** |
| Raw slides processed end to end (4912 × 3684 px each) | **1,706** |
| Bacteria detected and classified | **89,757** (median confidence 0.993) |
| Published dataset baseline (detection + segmentation) | > 85% accuracy |

\* Measured on tiles seen during training, so it shows segmentation quality rather than generalisation. See [Limitations](#limitations).

## How the pipeline works

```mermaid
flowchart LR
    A[Raw slide<br/>4912 × 3684 px] --> B[Sliding-window tiles<br/>640 × 640, 96 px overlap]
    B --> C[Stage 1: Mask R-CNN<br/>ResNet-50 + FPN<br/>finds each bacterium]
    C --> D[Global NMS<br/>removes duplicates<br/>at tile seams]
    D --> E[Normalisation Bridge<br/>masked CLAHE<br/>64 × 64 crop]
    E --> F[Stage 2: DenseNet-121<br/>4-class classifier]
    F --> G[Slide-level report<br/>counts and % per class]
```

1. **Stage 1, instance segmentation.** Mask R-CNN (ResNet-50 + Feature Pyramid Network, COCO-pretrained) detects and outlines every bacterial cell in cluttered clinical images full of host cells, mucus and debris.
2. **Normalisation Bridge.** Each cell is cut out with its mask, contrast-enhanced with CLAHE applied only inside the mask and only on the lightness channel (so the stain colour is untouched), then resized to 64 × 64 without distorting its shape.
3. **Stage 2, classification.** DenseNet-121 (ImageNet-pretrained), trained with class-weighted cross-entropy, sorts each cell into Gram-positive cocci, Gram-negative cocci, Gram-positive bacilli or Gram-negative bacilli.
4. **Full-slide inference.** Raw slides are tiled, run through both stages, de-duplicated with non-maximum suppression and aggregated into per-slide reports.

| Stage 1: ground truth (red) vs predicted masks (green) | Stage 2 inputs: masked-CLAHE crops per class |
| --- | --- |
| ![Segmentation](assets/segmentation_gt_vs_pred.jpg) | ![Cell crops](assets/cell_crops_by_class.jpg) |

## Classification results

| Class | Precision | Recall | F1 | Validation cells |
| --- | --- | --- | --- | --- |
| Gram-negative cocci | 0.914 | 0.925 | 0.920 | 482 |
| Gram-positive cocci | 0.869 | 0.906 | 0.887 | 212 |
| Gram-negative bacilli | 0.977 | 0.933 | 0.955 | 855 |
| Gram-positive bacilli | 0.809 | 0.915 | 0.859 | 176 |
| **Macro average** | **0.892** | **0.920** | **0.905** | 1,725 |

![Confusion matrix](assets/confusion_matrix.png)

Almost all errors are between cells of the **same shape but opposite stain** (for example Gram-negative bacilli predicted as Gram-positive bacilli). Shape is learned almost perfectly; the subtle stain colour is the hard part, which matches where human microbiologists most often disagree too.

## Key findings

**Stain-colour normalisation hurts in this task.** Reinhard normalisation is a standard preprocessing step in digital pathology, but here stain colour *is* the diagnostic signal. Measured with circular hue statistics, normalisation collapsed the colour gap between Gram-positive and Gram-negative cells from 17.4° to 1.6° (cocci) and from 20.8° to 1.0° (bacilli), so it was excluded from the final pipeline.

![Before and after Reinhard normalisation](assets/stain_normalisation_before_after.jpg)

**A simple fix handled class imbalance.** Gram-negative bacilli outnumber Gram-positive bacilli about 5 to 1. Class-weighted cross-entropy kept recall between 0.91 and 0.93 for every class, with no need for more complex losses.

**Label reconstruction made four-class training possible.** The segmentation annotations only record Gram stain, not shape. Matching each mask to its detection box by IoU recovered four-class labels for 11,495 cells, validated against the dataset's published totals with zero stain conflicts (2.78% of cells left unmatched and dropped).

**Colour augmentation was neutral.** Hue jitter capped below the measured class gap left macro F1 unchanged (0.9048 vs 0.9049), so the simpler model was kept.

## Dataset-wide inference

| Class | Bacteria detected | Share |
| --- | --- | --- |
| Gram-negative bacilli | 46,703 | 52.0% |
| Gram-negative cocci | 26,549 | 29.6% |
| Gram-positive bacilli | 8,858 | 9.9% |
| Gram-positive cocci | 7,647 | 8.5% |

![Confidence distributions](assets/confidence_distributions.png)

## Dataset

This project uses the public M-ROSE clinical bacterial dataset: 1,705 Gram-stained images (4912 × 3684 px) from lower respiratory tract specimens collected at the Chinese PLA General Hospital (2018–2022), with 11,824 manually labelled bacteria.

> Wang, X., Shi, Y., Guo, S. et al. (2024). *A Clinical Bacterial Dataset for Deep Learning in Microbiological Rapid On-Site Evaluation.* Scientific Data, 11, 608. https://doi.org/10.1038/s41597-024-03370-5

Download: [Zenodo record 10526360](https://zenodo.org/records/10526360). The dataset is not included in this repository.

## How to run

The notebook is designed for **Google Colab with a GPU runtime** (developed on a single NVIDIA T4).

1. Download the dataset from Zenodo and upload the `RawImageDataSet`, `DetectionDataSet` and `SegmentationDataSet` folders to your Google Drive.
2. Open the notebook in Colab using the badge above.
3. In the first two code cells, update `PROJECT_DIR` and the three `DOWNLOADED_*` paths to match your Drive.
4. Select **Runtime → Change runtime type → GPU**, then run the sections in order. Training Stage 1 (50 epochs) and Stage 2 (40 epochs) takes several hours on a T4; the full 1,706-slide inference run also takes several hours.

To run locally instead:

```bash
git clone https://github.com/ABkukadiya/Automated-Bacterial-Detection-Classification-Pipeline-M-ROSE-Dataset.git
cd Automated-Bacterial-Detection-Classification-Pipeline-M-ROSE-Dataset
pip install -r requirements.txt
```

Then remove the Google Drive mount cell and point the path variables at your local copy of the dataset.

**Outputs:** `final_slide_level_report.csv` (one row per detected bacterium with class and confidence scores) and `per_slide_summary_report.csv` (counts and percentages per slide).

## Limitations

- **Segmentation metrics are optimistic.** The held-out split for Stage 1 was created after training on the full tile set, so the 0.93 IoU measures quality on seen data, not generalisation. Retraining on a proper held-out split is the first item of future work.
- **Four-class labels were reconstructed**, not natively annotated, although the crosswalk was validated (exact class totals, zero stain conflicts).
- **Full-slide results have no ground truth.** Raw slides are unlabelled, so detection counts were checked visually rather than measured; bacteria hidden behind host cells or debris may be missed.
- **Gram-positive precision is the weakest point** (0.869 cocci, 0.809 bacilli), driven by same-shape, opposite-stain confusion.

## Repository contents

```
├── M_Rose_Project.ipynb     Full pipeline: data prep, both models, experiments, inference, reports
├── requirements.txt         Python packages
├── assets/                  Figures used in this README
└── README.md
```

Trained model weights are not included because of their size.

## Tech stack

Python · PyTorch · Torchvision · OpenCV · NumPy · pandas · scikit-learn · Matplotlib · seaborn · Google Colab

## Author

**Ashish Kukadiya** · [LinkedIn](https://www.linkedin.com/in/theashishkukadiya/) · [GitHub](https://github.com/ABkukadiya)
