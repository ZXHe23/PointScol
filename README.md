# PointScol: A Radiation-Free Screening System for Adolescent Idiopathic Scoliosis Using Deep Learning on 3D Back Surface Point Clouds


## 📝 Abstract
Early screening for Adolescent Idiopathic Scoliosis (AIS) is crucial for preventing deformity progression. Although traditional X-ray imaging is the gold standard, its cumulative radiation risk cannot be ignored, limiting its application in large-scale frequent screening. To address this issue, this study proposes a novel radiation-free screening system named **PointScol**. The system utilizes 3D back surface point cloud data acquired by low-cost depth cameras and employs a two-stage deep learning framework for automated analysis.

The first stage uses an automated segmentation module to precisely extract the back Region of Interest (ROI), achieving standardized data processing. The second stage introduces a dual-branch diagnostic strategy: a binary classification network for high-sensitivity screening (determining the presence of scoliosis) and a 5-class network for refined severity grading (assessing Cobb angle ranges). Validation results on a multi-center dataset containing 128 subjects show that PointScol achieved **100.00%** screening sensitivity at a 10° Cobb angle threshold in the external cohort, safely ruling out healthy individuals without missing any cases requiring referral. An extended 5-class grading module provides further diagnostic value, offering nuanced severity insights to guide referral urgency and optimize medical resource allocation for high-risk patients. As a safe and highly efficient clinical filter, PointScol reliably prevents unnecessary radiation exposure for healthy adolescents while ensuring prioritized interventions for those most in need.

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
1.  **Resampling**: Unifies the number of points (e.g., 10000 points).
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
