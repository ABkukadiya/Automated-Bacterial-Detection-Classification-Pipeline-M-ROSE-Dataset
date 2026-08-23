# Automated Bacterial Detection & Classification Pipeline — M-ROSE Dataset

## 📖 Project Overview
This project implements a two-stage deep learning pipeline for the automated detection and morphological classification of bacterial cells from real clinical M-ROSE micrographs. The system identifies individual bacterial instances and categorizes them into four distinct classes based on Gram stain and shape.

## ✨ Key Features
*   **Stage 1 - Instance Segmentation:** Utilizes Mask R-CNN (ResNet50 + FPN backbone) to accurately detect and mask individual bacterial cells in high-resolution images.
*   **Normalization Bridge:** Applies Masked CLAHE contrast equalization exclusively within detected cell masks to standardize visual features, coupled with aspect-preserving resizing.
*   **Stage 2 - Morphological Classification:** Employs a DenseNet121 model trained with class-weighted cross-entropy to classify cells into four categories: Gram-negative cocci, Gram-positive cocci, Gram-negative bacilli, and Gram-positive bacilli.
*   **Full-Slide Inference:** Implements sliding-window tiling (640x640) with global Non-Maximum Suppression (NMS) to process massive raw microscope slides (4912x3684) efficiently.
*   **Slide-Level Aggregation & Reporting:** Generates comprehensive CSV reports detailing per-instance confidence scores and slide-level bacterial composition for clinical analysis.

## 🛠️ Technologies Used
*   **Languages:** Python 3.x
*   **Deep Learning Frameworks:** PyTorch, Torchvision
*   **Computer Vision:** OpenCV (cv2), PIL
*   **Data Processing & Machine Learning:** Pandas, NumPy, Scikit-learn
*   **Visualization:** Matplotlib, Seaborn

## 🚀 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/m-rose-bacterial-pipeline.git
   cd m-rose-bacterial-pipeline
   ```

2. **Install dependencies:**
   ```bash
   pip install torch torchvision opencv-python pandas numpy scikit-learn matplotlib seaborn pycocotools
   ```
   *(Note: Ensure you have PyTorch installed with CUDA support if you intend to run inference on a GPU).*

## 💡 Usage

This pipeline is designed to run sequentially within a Jupyter Notebook or Google Colab environment.

1. Open the main pipeline notebook.
2. Update the `PROJECT_DIR` and dataset paths to point to your local or mounted Google Drive directories containing the M-ROSE dataset.
3. Run the notebook sequentially to:
    * Train or load the Stage 1 Mask R-CNN model.
    * Train or load the Stage 2 DenseNet121 model.
    * Execute full-slide inference on raw `.jpg` slides using the sliding-window approach.
    * Generate the final output reports (`final_slide_level_report.csv` and `per_slide_summary_report.csv`).

## 📊 Results Summary
* **Segmentation Quality:** Achieved a Mean IoU of 0.93 for bacterial instance masking.
* **Classification Performance:** Reached a Macro F1-Score of 0.905 across the 4 bacterial classes.
* **Processing Scale:** Successfully evaluated across 1,706 full-resolution raw slides, detecting over 89,000 bacterial instances with a median classification confidence of 0.993.

## ⚠️ Known Limitations
* Ground-truth classes for segmentation were reconstructed via bounding box IoU matching against a separate detection dataset.
* Gram-positive precision is slightly lower due to inherent and continuously-distributed color variability in real-world Gram stains.
