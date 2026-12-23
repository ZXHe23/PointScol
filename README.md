# PointScol: High-sensitivity radiation-free triage for adolescent idiopathic scoliosis via 3D point cloud geometry


## 📝 Abstract
Widespread screening for Adolescent Idiopathic Scoliosis (AIS) is critical for early intervention, yet conventional pathways are bottlenecked by the cumulative radiation risks of radiography and the subjectivity of physical examinations. While recent 2D computer vision approaches offer non-invasive alternatives, they suffer from a "dimensionality gap," failing to capture the complex spatial asymmetries essential for accurate spinal evaluation. To address this, we present PointScol, a radiation-free, deep-learning triage system that directly processes 3D back-surface point clouds. Developed and validated on a multi-center dataset of 765 individuals, the framework integrates automated dorsal-region segmentation with geometry-aware classification. For the primary screening task (referral threshold of >10° Cobb angle), PointScol achieved 100.00% observed sensitivity in an independent external validation cohort (n = 129). Furthermore, an exploratory five-class analysis demonstrated the framework's capacity to capture severity-related geometric representations. These findings support the potential of PointScol as a high-sensitivity, radiation-free triage tool for large-scale AIS screening.

## ✨ Features
*   🚫 **Radiation-Free Screening**: Based on 3D back surface point clouds, completely eliminating X-ray radiation risks, suitable for long-term monitoring of adolescents.
*   🧠 **Two-Stage Deep Learning Framework**: Combines automated ROI extraction with refined diagnosis to ensure analysis accuracy and robustness.
*   🎯 **"Zero Missed Diagnosis" Capability**: The binary classification network is optimized for AIS screening, achieving 100% sensitivity.
*   📏 **Refined Grading**: The 5-class model provides nuanced severity insights to guide referral urgency and optimize medical resource allocation.
*   🤖 **Automated Workflow**: Fully automated processing from raw point cloud data to final diagnostic results, reducing human error.

## 🏗️ System Architecture
PointScol adopts a serial two-stage design:

### Stage 1: Automated Segmentation Module ✂️
*   **Input**: Raw full-body or back 3D point cloud.
*   **Function**: Uses a deep network to automatically identify and segment the back Region of Interest (ROI).
*   **Purpose**: Removes background noise and irrelevant body parts (such as arms, head), standardizing input data to focus on spinal morphological features.

### Stage 2: Dual-Branch Diagnostic Strategy ⚖️
This stage contains two deep learning networks handling different clinical tasks:
1.  **Binary Classification Network**:
    *   **Task**: Determines whether the subject has scoliosis (Cobb angle ≥ 10°).
    *   **Feature**: High sensitivity design to ensure no potential patients are missed.
2.  **5-Class Grading Network**:
    *   **Task**: Grades severity for confirmed patients (e.g., 0-10°, 11-20°, 21-30°, 31-40°, >40°).
    *   **Feature**: Refined assessment to help identify severe cases requiring surgical intervention.

## ⚙️ Installation

### Requirements
*   Linux / Windows
*   Python 3.8+
*   CUDA 11.3+ (Recommended)
*   PyTorch 1.10+

### Installation Steps 📦

It is recommended to use conda to create a virtual environment:

```bash
# Create and activate virtual environment
conda create -n pointscol python=3.8
conda activate pointscol

# Install PyTorch (Please choose the appropriate command based on your CUDA version, example below)
conda install pytorch==1.10.1 torchvision==0.11.2 torchaudio==0.10.1 cudatoolkit=11.3 -c pytorch -c conda-forge

# Clone repository
git clone https://github.com/ZXHe23/PointScol.git
cd PointScol

# Install other dependencies
pip install -r requirements.txt
```

## 📂 Data Preparation

Due to patient privacy and institutional review board requirements, the raw 3D imaging data and clinical records are not publicly available. All data requests supporting the results of this study should be directed to the corresponding author (J.L.Y.).

### Data Format
For detailed directory structure and format instructions, please refer to [DATASET.md](./DATASET.md).

### Data Preprocessing
The system has built-in preprocessing scripts that automatically perform the following operations:
1.  **Resampling**: Unifies the number of points (e.g., 1024 points).
2.  **Normalization**: Normalizes the point cloud to zero mean and unit variance.
3.  **Format Conversion**: Generates `.dat` or `.h5` files required by the model.

## 🚀 Usage

We provide a one-click script `script/run_test.sh` to run the complete testing workflow.

### Run Test ▶️

```bash
bash script/run_test.sh
```

### Script Explanation (`script/run_test.sh`) 📜
The script executes the following three stages sequentially:
1.  **Data Generation**: Calls `tools/generate_datasets.py` to convert raw point clouds into model testing format.
2.  **Model Inference**: Iterates through all pre-trained models (total 7), performs inference on data, and saves results.
3.  **Result Analysis**: Calls `tools/5class_code.py` to aggregate results from all models and calculate final accuracy and confusion matrix.
