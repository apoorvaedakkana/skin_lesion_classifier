# AI-Powered Skin Lesion Classification System

This project implements a multimodal deep learning system for classifying skin lesions into six categories using both image and clinical data.

## Table of Contents

-   [Project Overview](#project-overview)
-   [Technical Components](#technical-components)
-   [Dataset](#dataset)
-   [Setup Instructions](#setup-instructions)
-   [Usage](#usage)
-   [File Structure](#file-structure)
-   [Explainability (Grad-CAM)](#explainability-grad-cam)
-   [Contributing](#contributing)
-   [License](#license)

## Project Overview

The system is designed to assist in the diagnosis of dermatological conditions by integrating visual data (skin lesion images) and tabular clinical metadata. It uses a hybrid neural network model built with PyTorch.

## Technical Components

-   **Multimodal Model Architecture:**
    -   **Image Modality:** Pre-trained ResNet-18 for image feature extraction (transfer learning).
    -   **Clinical Modality:** Multi-Layer Perceptron (MLP) for processing tabular clinical data.
    -   **Fusion and Classification:** Features from both modalities are combined and fed into a final classification layer.
-   **Explainability:** Grad-CAM (Gradient-weighted Class Activation Mapping) for generating heatmaps to highlight important image regions.
-   **Tools and Libraries:** Python, PyTorch, Albumentations, OpenCV, Pandas, Scikit-learn, Matplotlib, Seaborn.

## Dataset

This project uses the **PAD-UFES-20 dataset**.

**Acquisition & Organization:**
1.  Search for "PAD-UFES-20 dataset" online (e.g., Kaggle, academic repositories).
2.  Download the dataset, which typically includes image files and a CSV file with clinical metadata.
3.  **Crucially, organize the downloaded data into your `data/` directory as follows:**
    -   Place images that belong to "part 1" of the dataset into `data/part1_images/`.
    -   Place images that belong to "part 2" of the dataset into `data/part2_images/`.
    -   Place the clinical metadata CSV file (`PAD-UFES-20.csv`) directly into `data/`.

**Expected Data Structure:**

```
skin_lesion_classifier/
├── data/
│   ├── part1_images/
│   │   ├── img_001.jpg
│   │   ├── img_003.jpg
│   │   └── ...
│   ├── part2_images/
│   │   ├── img_002.jpg
│   │   ├── img_004.jpg
│   │   └── ...
│   └── PAD-UFES-20.csv
└── ...
```

## Setup Instructions

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd skin_lesion_classifier
    ```
    (Note: If you are building from scratch, you'll create the files manually instead of cloning.)

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    # On Windows:
    .\venv\Scripts\activate
    # On macOS/Linux:
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download and place the PAD-UFES-20 dataset** as described in the [Dataset](#dataset) section, ensuring images are in `part1_images` and `part2_images`.

## Usage

### 1. Train the Model

To train the multimodal classification model, run the `train.py` script. This will save the best performing model based on validation loss.

```bash
python train.py
```
The trained model will be saved in the `models/` directory (e.g., `models/multimodal_classifier_best.pth`). Training and validation loss/accuracy plots will be saved in the `plots/` directory.

### 2. Make Predictions and Evaluate

After training, you can use the `predict.py` script to evaluate the model's performance on the full dataset (or a test set if you create one) and generate Grad-CAM heatmaps.

```bash
python predict.py
```
This script will:
-   Load the best trained model.
-   Generate a classification report and confusion matrix.
-   Save confusion matrix plot in `predictions/` directory.
-   Generate and save Grad-CAM visualizations for a subset of predictions in the `predictions/` directory.

## File Structure

```
skin_lesion_classifier/
├── data/                       # Contains the PAD-UFES-20 dataset (images and metadata CSV)
│   ├── part1_images/           # Images from part 1 of the dataset
│   ├── part2_images/           # Images from part 2 of the dataset
│   └── PAD-UFES-20.csv         # Clinical metadata
├── models/                     # Directory to save trained model checkpoints
├── plots/                      # Directory to save training plots (loss, accuracy)
├── predictions/                # Directory to save prediction results and Grad-CAM visualizations
├── requirements.txt            # List of Python dependencies
├── dataset.py                  # Custom PyTorch Dataset for loading image and clinical data
├── model.py                    # Defines the multimodal neural network architecture
├── train.py                    # Script for training the model
├── predict.py                  # Script for making predictions, evaluation, and Grad-CAM
├── utils.py                    # Utility functions (e.g., plotting)
└── README.md                   # This README file
```

## Explainability (Grad-CAM)

Grad-CAM is implemented in `predict.py` to provide visual explanations of the model's decisions. It generates heatmaps overlaid on the original images, highlighting the regions that were most influential in the model's classification. These heatmaps are saved in the `predictions/` directory when `predict.py` is run.

## Contributing

Feel free to fork the repository, make improvements, and submit pull requests.

## License

This project is open-source and available under the MIT License.
