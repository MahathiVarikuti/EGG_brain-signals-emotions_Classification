# EEG Emotion Classifier

**EEG Brain Signals based Emotion Classification using ML & Deep Learning**

This project classifies human emotional states — Positive, Neutral, and Negative — from EEG brainwave signals recorded using a Muse headband. It compares the performance of five classical machine learning models against an LSTM deep learning model.

---

## Problem Statement

Traditional emotion recognition relies on facial expressions or speech, which can be ambiguous or consciously controlled. EEG signals directly capture brain activity, providing a more objective reflection of mental state. This project explores whether machine learning models can reliably classify emotions from raw brainwave data.

---

## Solution

1. EEG data is recorded from participants exposed to emotion-evoking video stimuli
2. FFT-based statistical features are extracted from four electrode channels
3. Features are normalized and labels are one-hot encoded
4. Multiple classifiers are trained and compared
5. Models are evaluated on accuracy, precision, recall, F1-score, and confusion matrices

---

## Tech Stack

- **Language:** Python 3.11
- **Deep Learning:** TensorFlow, Keras (LSTM model)
- **Machine Learning:** Scikit-learn (GNB, SVM, LR, DT, RF)
- **Data Handling:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook / Kaggle

---

## Dataset

> **Note:** This project uses a publicly available dataset from Kaggle. No data was self-collected.

- **Source:** EEG Brainwave Dataset: Feeling Emotions — Kaggle (processed by Ahmed Raza Khanzada)
- **Participants:** 2 individuals (1 male, 1 female), 3 minutes per emotional state
- **Device:** Muse EEG Headband (dry electrodes)
- **Electrodes:** TP9, AF7, AF8, TP10
- **Features:** FFT-derived statistical features (`fft_0_b` to `fft_749_b`)
- **Labels:** POSITIVE, NEUTRAL, NEGATIVE

---

## Features

* **Data Visualization**
  Plots emotion class distribution and per-class FFT signal graphs for Positive, Neutral, and Negative states.

* **Preprocessing Pipeline**
  Label encoding, StandardScaler normalization, one-hot encoding, and 80/20 train-test split.

* **5 Classical ML Models**
  Gaussian Naive Bayes, SVM (linear kernel), Logistic Regression, Decision Tree, and Random Forest — all trained and evaluated on the same feature set.

* **LSTM Deep Learning Model**
  Sequential model with Embedding → LSTM → Dropout → Dense (softmax) layers, trained for 50 epochs with Adam optimizer.

* **Comparative Evaluation**
  Classification reports and confusion matrix heatmaps generated for all six models side by side.

* **Model Export**
  Trained LSTM model saved as `eeg_classification_model.h5`.

---

## ML Pipeline

```
Raw EEG CSV → Label Encoding → StandardScaler → One-Hot Encoding → Train/Test Split
                                        ↓
              Classical Models (GNB, SVM, LR, DT, RF) ──┐
                                                          ├──▶ Classification Report + Confusion Matrix
              LSTM Model (Embedding → LSTM → Dense) ─────┘
```

---

## Results

| Model | Accuracy |
|-------|----------|
| **Logistic Regression** | **97%** |
| Support Vector Machine | 96% |
| Decision Tree | 95% |
| Random Forest | 95% |
| LSTM (Deep Learning) | 85% |
| Gaussian Naive Bayes | 65% |

**Key finding:** Classical ML models — particularly Logistic Regression — significantly outperformed the LSTM. The pre-extracted statistical features were highly linearly separable, giving simpler models an edge over the deep learning approach.

---

## Installation & Usage

### 1. Install Dependencies

```bash
pip install numpy pandas seaborn matplotlib scikit-learn tensorflow jupyter
```

### 2. Download Dataset

Download `emotions.csv` from Kaggle (search: "EEG Brainwave Dataset Feeling Emotions") and place it in your working directory.

### 3. Update Dataset Path

In the notebook, update the path in the data loading cell:

```python
data = pd.read_csv("path/to/emotions.csv")
```

### 4. Run the Notebook

```bash
jupyter notebook eeg-brain-signals-emotion-classification.ipynb
```

Run all cells sequentially to preprocess data, train all models, and view results.

---

## Future Improvements

- **Larger Dataset:** Collect data from a more diverse participant pool to improve generalization beyond individual-specific patterns.
- **End-to-End Deep Learning:** Feed raw or spectrogram-transformed EEG time-series directly into LSTMs/CNNs, bypassing manual feature extraction.
- **More Emotion Categories:** Extend beyond 3 classes to a valence-arousal 2D model for richer emotional nuance.
- **Real-Time BCI System:** Deploy the Logistic Regression model for live EEG capture and real-time emotion monitoring via the Muse headband.

---

## References

- Pedregosa *et al.*, "Scikit-learn: Machine Learning in Python," *JMLR*, vol. 12, 2011.
- Abadi *et al.*, "TensorFlow: A System for Large-Scale Machine Learning," *OSDI '16*, 2016.
- Alhagry *et al.*, "Emotion Recognition Based on EEG Signals Using LSTMs," *IJACSA*, vol. 8, no. 10, 2017.
- Krigolson *et al.*, "Choosing a 'Muse': Validation of a Low-Cost, Portable EEG System," *Frontiers in Neuroscience*, vol. 11, 2017.
