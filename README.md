# Brain Tumor Classification from MRI using CNNs

A convolutional neural network built from scratch with TensorFlow/Keras that classifies brain MRI scans into **four classes**: glioma, meningioma, pituitary tumor, and no tumor.

**Test accuracy: 97.4%** on 1,311 held-out MRI images.

> Course project for **EMAI-641 Deep Learning**, Professional Master in Artificial Intelligence, King Abdulaziz University (Fall 2025).

![Sample MRI images](images/sample_mri.png)

---

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle): 7,023 images.

| Class | Training | Testing |
|---|---:|---:|
| Glioma | 1,321 | 300 |
| Meningioma | 1,339 | 306 |
| No tumor | 1,595 | 405 |
| Pituitary | 1,457 | 300 |
| **Total** | **5,712** | **1,311** |

<p align="center"><img src="images/class_distribution.png" width="480"></p>

The images come in different sizes (e.g. 512×512, 309×236, 244×206), so all images are resized to **128×128** and normalized to [0, 1].

## Approach

1. **Exploratory analysis**: class balance, visual inspection, pixel‑intensity distributions, image shapes.
2. **Preprocessing & augmentation**: rescaling, small rotations (±10°), brightness jitter (0.85–1.15), shear, horizontal flips. Strong augmentations were found to distort MRI structures and hurt accuracy, so they were kept mild.
3. **Model experiments**: four CNN variants comparing depth, pooling type, kernel size, dropout and learning rate.
4. **Evaluation**: confusion matrix and per‑class precision/recall/F1 on the separate test set.

### Experiments

| # | Changes | Test accuracy |
|---|---|---:|
| 1 | 3 conv blocks (32→128), 3×3 kernels, MaxPool, no dropout | 94% |
| 2 | + 4th conv block (256), Dropout 0.4, batch 64 | 95% |
| 3 | AveragePooling instead of MaxPooling, LR 1e‑4 | 85% |
| **4** | **4×4 kernels, 3×3 MaxPool, Dropout 0.4, EarlyStopping** | **97.4%** |

### Final architecture (Experiment 4)

```
Input 128×128×3
→ [Conv2D 32, 4×4, ReLU → MaxPool 3×3]
→ [Conv2D 64, 4×4, ReLU → MaxPool 3×3]
→ [Conv2D 128, 4×4, ReLU → MaxPool 3×3]
→ [Conv2D 256, 4×4, ReLU → MaxPool 3×3]
→ Flatten → Dense 256 (ReLU) → Dropout 0.4 → Dense 4 (Softmax)
```

~757K parameters · Adam (lr = 0.001) · categorical cross‑entropy · batch size 64 · up to 15 epochs with EarlyStopping (patience 5, restore best weights).

## Results

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Glioma | 0.99 | 0.94 | 0.96 |
| Meningioma | 0.94 | 0.95 | 0.95 |
| No tumor | 0.98 | 1.00 | 0.99 |
| Pituitary | 0.99 | 0.99 | 0.99 |
| **Overall accuracy** | | | **0.974** |

<p align="center">
  <img src="images/training_accuracy.png" width="420">
  <img src="images/training_loss.png" width="420">
</p>

<p align="center"><img src="images/confusion_matrix.png" width="380"><br>
<em>Confusion matrix on the test set (0 = glioma, 1 = meningioma, 2 = no tumor, 3 = pituitary)</em></p>

Most errors come from **glioma being predicted as meningioma** (16 of 300), which are the two classes that look most alike on MRI.

## Project structure

```
brain-tumor-cnn/
├── notebooks/
│   └── brain_tumor_cnn.ipynb   # EDA, preprocessing, 4 experiments, evaluation
├── images/                     # Figures used in this README
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/HrAbdullah1/brain-tumor-cnn.git
cd brain-tumor-cnn
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the [dataset from Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and extract it into `notebooks/brain-tumor-mri-dataset/` so it contains `Training/` and `Testing/`. Then open the notebook:

```bash
jupyter notebook notebooks/brain_tumor_cnn.ipynb
```

## Limitations & future work

- The validation split is drawn from the training folder while the training generator uses the full folder, so **validation accuracy is optimistic**. The test set is fully separate, which is why the results above use test numbers only. A clean train/validation split is the first fix.
- Try transfer learning (e.g. EfficientNet, ResNet50) and Grad‑CAM to show which regions drive each prediction.
- Use k‑fold cross‑validation for more reliable model comparison.

## Team

- **Abdullah Alharthi**
- Salman Alshareef

## Tech stack

Python · TensorFlow / Keras · scikit‑learn · OpenCV · pandas · NumPy · Matplotlib · Seaborn
