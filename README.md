# DeepFake Multimodal Detection

## Project Overview

This project implements a multimodal deepfake detection system.  It leverages various data modalities to identify manipulated media, providing a robust and accurate detection mechanism.  The system includes training, inference, and evaluation capabilities.

## Features

* **Data Handling:**  Download, preprocess, and manage datasets for training and inference. (`datasets/download_datasets.sh`, `datasets/preprocess.py`)
* **Model Training:** Train a multimodal transformer model for deepfake detection. (`models/train.py`, `models/multimodal_transformer.py`)
* **Model Evaluation:** Evaluate the performance of the trained model. (`models/evaluate.py`)
* **Deepfake Detection:** Detect deepfakes using the trained model. (`inference/detect_deepfake.py`)
* **Interactive Demo:** Explore the deepfake detection capabilities through an interactive Jupyter Notebook demo. (`inference/demo.ipynb`)
* **Configuration Management:**  Easily manage project configurations. (`utils/config.py`)
* **Performance Metrics:** Track and analyze model performance using various metrics. (`utils/metrics.py`)


## Installation

This project uses `pip` for dependency management.  Ensure you have Python 3 installed.  Create a virtual environment (recommended) and install the required packages:

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### Data Preparation:

1. Download datasets: `bash datasets/download_datasets.sh`
2. Preprocess datasets: `python datasets/preprocess.py`

### Model Training:

```bash
bash train.sh
```

### Deepfake Detection:

For a command-line interface:
```bash
python inference/detect_deepfake.py <path_to_media>
```

For an interactive demo:
```bash
jupyter notebook inference/demo.ipynb
```

### Model Evaluation:

Run the evaluation script: `python models/evaluate.py <path_to_results>`


## Contact

For issues, contact **Akash Duddekunta**.

....
