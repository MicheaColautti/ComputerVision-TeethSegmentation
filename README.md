# Teeth Segmentation on Dental X-rays

**Course:** Computer Vision and Deep Learning
**Academic year:** 2026/2027
**Institution:** SUPSI DTI, Bachelor in Computer Science

**Authors:** Michea Colautti, Claudia Grigorean

## Goal

Segment the teeth in panoramic dental X-ray images. The task is binary: every pixel is either **tooth** (1) or **background** (0). We compare classic machine learning approaches that classify single pixels or patches with fully convolutional deep learning models.

## Dataset

[Teeth Segmentation on Dental X-ray Images](https://www.kaggle.com/datasets/humansintheloop/teeth-segmentation-on-dental-x-ray-images) (Humans in the Loop, Kaggle).

- 598 grayscale panoramic X-rays (about 2041 x 1024 pixels), with one mask per image.
- The original masks give each tooth (FDI numbering) its own colour. We merge them into a binary mask, where a pixel is a tooth if any mask channel is greater than 0.
- Teeth cover about 14% of the pixels, so the classes are imbalanced.
- Masks 178, 300 and 586 are empty (no teeth annotated), so we exclude them.

Expected location: `Teeth Segmentation PNG/d2/` (images, plus masks in `masks_machine/`).

## Project structure

| Part | Content |
|------|---------|
| Part 1 | Pixel and patch classifiers: logistic regression, KNN, random forest, SVM, MLP, small CNN |
| Part 2 | Fully convolutional networks: FCN and U-Net |

## Notebooks

| Notebook | Description |
|----------|-------------|
| `Baseline.ipynb` | Dataset exploration: images, multi-class masks and the `load_binary_mask` helper |
| `Tasks23.11.26.ipynb` | Working notebook: images and binary masks, then random sampling of 100 tooth and 100 background pixels per image, drawn on the X-rays |

## How to run

1. Create a Python 3 environment (conda or venv).
2. Install the main dependencies:
   ```bash
   pip install numpy matplotlib pillow opencv-python scikit-learn pandas jupyter
   ```
   Part 2 will also need a deep learning framework (e.g. PyTorch).
3. Download the dataset from Kaggle and place it in `Teeth Segmentation PNG/d2/`.
4. Start Jupyter and open the notebooks in order:
   ```bash
   jupyter notebook
   ```
