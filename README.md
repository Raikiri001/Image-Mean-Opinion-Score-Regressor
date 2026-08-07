# Image Mean Opinion Score Regressor

![Language](https://img.shields.io/badge/Language-Python-blue?style=flat-square)
![Framework](https://img.shields.io/badge/Framework-TensorFlow%2FKeras-orange?style=flat-square)
![Domain](https://img.shields.io/badge/Domain-Machine%20Learning-9cf?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-green?style=flat-square)

## Description

This project trains a deep learning model to predict the Mean Opinion Score (MOS) of an image's overall visual quality, a regression task commonly used in no-reference image quality assessment (IQA). It is built for anyone experimenting with perceptual image quality models, using an EfficientNetB2 backbone paired with a custom regression head. The model is trained on the BIQ2021 dataset via a two-stage transfer learning approach: the backbone is first frozen while the head learns, then unfrozen for full fine-tuning. It exists as an end-to-end reference pipeline covering dataset exploration, training, and evaluation for image quality regression.

## Features

- Loads and splits the BIQ2021 dataset (80% train / 10% validation / 10% test)
- Exploratory data analysis: sample image grids, MOS and standard deviation distributions, top/bottom scoring samples
- `tf.data` pipeline with resizing, batching, prefetching, and training-time augmentation (random flips, random 90° rotations)
- EfficientNetB2 backbone (ImageNet weights) with a custom dense regression head (sigmoid output for MOS in [0, 1])
- Two-stage transfer learning: frozen-backbone warm-up, then full fine-tuning with a cosine-decay learning rate schedule
- AdamW optimiser, Huber loss, and early stopping with best-weight restoration
- Evaluation via MAE, MSE, RMSE, Pearson r, Spearman ρ, and R²
- Prediction visualisations: scatter plots vs. ground truth, predicted/true KDE overlays, and best/worst prediction samples
- Saves the trained model to a `.keras` file

## Technologies Used

- Python
- TensorFlow / Keras (EfficientNetB2, AdamW, Huber loss, CosineDecay)
- pandas / NumPy
- scikit-learn (train/test split, regression metrics)
- SciPy (Pearson and Spearman correlation)
- Matplotlib / Seaborn
- kagglehub
- Google Colab (developed and run on a Colab A100 GPU runtime)

## Installation

1. Open `Image_MOS_Regressor.ipynb` in Google Colab (recommended, GPU runtime) or Jupyter with a GPU-enabled environment.
2. Install the required packages if running outside Colab:
   ```bash
   pip install tensorflow pandas numpy matplotlib seaborn scikit-learn scipy kagglehub
   ```
3. Download the [BIQ2021 dataset](https://www.kaggle.com/datasets) from Kaggle (images + `BIQ2021.csv`).
4. Update the `ds_path_str` variable in the notebook to point to the local directory containing the dataset.

## Usage

1. Run the notebook cells in order from top to bottom.
2. The "Dataset gathering and preparation" section loads and explores the BIQ2021 data.
3. The "Creating and Training Model" section builds the EfficientNetB2-based model and runs both training stages.
4. The "Evaluating EfficientNet B2 Model" section reports metrics and plots for the train, validation, and test sets.
5. The final cell saves the trained model to `model_weights.keras`.

## File Structure

```
Image-Mean-Opinion-Score-Regressor/
└── Image_MOS_Regressor.ipynb   # End-to-end notebook: data loading, EDA, model training, evaluation, and saving
```

## Known Issues / Limitations

- The dataset path (`ds_path_str = "/ds"`) is hardcoded and must be manually updated to match the environment.
- No standalone inference script; predictions can currently only be run from within the notebook.
- Second-stage training (up to 200 epochs, full backbone fine-tuning) is GPU-intensive and was developed against a Colab A100 runtime.
- No `requirements.txt` or environment file is included.

## Future Improvements

- Add a `requirements.txt` / environment file for reproducible setup
- Add a standalone inference script or lightweight demo for running predictions without retraining
- Make the dataset path configurable (e.g., via argument or environment variable) instead of hardcoded
- Benchmark alternative backbones (e.g., EfficientNetV2, ViT) against the current EfficientNetB2 model

## Author(s)

Raikiri001
