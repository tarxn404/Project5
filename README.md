# Breast Cancer Classification using an Artificial Neural Network

An Artificial Neural Network (ANN) built with TensorFlow/Keras that classifies breast tumour measurements as **malignant** or **benign**, using the Breast Cancer Wisconsin (Diagnostic) dataset from scikit-learn.

> **Disclaimer:** This is a classroom machine-learning exercise. It is **not** a clinical or medical diagnostic tool and must not be used to make health decisions.

---

## Table of Contents

- [Project Objective](#project-objective)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [Technologies Used](#technologies-used)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Project Objective

Develop a machine learning model using an ANN that learns patterns in cell nucleus measurements and predicts whether a tumour is:

- **Benign** (non-cancerous), label `1`
- **Malignant** (cancerous), label `0`

## Dataset

The built-in **Breast Cancer Wisconsin (Diagnostic)** dataset from scikit-learn.

| Property | Value |
|---|---|
| Dataset name | Breast Cancer Wisconsin (Diagnostic) |
| Total records | 569 |
| Features | 30 numerical features |
| Target classes | 2 |
| Input | Cell nucleus measurements (radius, texture, perimeter, area, smoothness, concavity and more) |
| Output | Benign or Malignant |
| Target labels | `0` = Malignant, `1` = Benign |

The dataset has no missing values and loads directly with:

```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
```

## Project Workflow

1. **Load the data** from scikit-learn.
2. **Explore the data**: class distribution, benign vs malignant comparison of key features, correlation heatmap.
3. **Split the data** into 80% training and 20% testing, stratified to keep the class ratio equal.
4. **Scale the features** with `StandardScaler`, fitted on the training data only to avoid data leakage.
5. **Build the ANN** with Keras.
6. **Train the model** with early stopping.
7. **Evaluate the model** with accuracy, a classification report, a confusion matrix and a ROC curve.
8. **Predict** on a new sample.
9. **Compare** with a Logistic Regression baseline.

## Model Architecture

| Layer | Type | Units | Activation |
|---|---|---|---|
| Input | Input | 30 features | |
| Hidden 1 | Dense | 16 | ReLU |
| Regularisation | Dropout | rate 0.2 | |
| Hidden 2 | Dense | 8 | ReLU |
| Regularisation | Dropout | rate 0.2 | |
| Output | Dense | 1 | Sigmoid |

**Training configuration**

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Loss | Binary cross-entropy |
| Batch size | 16 |
| Max epochs | 100 |
| Validation split | 20% of the training data |
| Early stopping | Monitors validation loss, patience 10, restores best weights |
| Random seed | 42 |

**Why these choices**

- **Feature scaling** puts all 30 features on a similar range so training is stable.
- **ReLU** is a standard hidden-layer activation that trains efficiently.
- **Dropout** reduces overfitting by switching off random neurons during training.
- **Sigmoid** outputs a probability between 0 and 1. Above 0.5 is classified as benign.
- **Binary cross-entropy** is the standard loss for two-class problems.
- **Early stopping** halts training when validation loss stops improving.

## Results

> Replace the values below with the numbers from your own run.

| Metric | Value |
|---|---|
| Test accuracy | XX.XX% |
| Test loss | X.XXXX |
| Precision (Malignant / Benign) | X.XX / X.XX |
| Recall (Malignant / Benign) | X.XX / X.XX |
| F1-score (Malignant / Benign) | X.XX / X.XX |
| ROC AUC | X.XXX |
| Logistic Regression accuracy (baseline) | XX.XX% |

**Figures** (add screenshots to an `images/` folder and update the file names):

![Class distribution](images/class_distribution.png)
![Benign vs malignant measurements](images/benign_vs_malignant.png)
![Training curves](images/training_curves.png)
![Confusion matrix](images/confusion_matrix.png)
![ROC curve](images/roc_curve.png)

**Reading the confusion matrix**

- Malignant correctly predicted as malignant
- Benign correctly predicted as benign
- Malignant wrongly predicted as benign (the more serious error type, because a real case would be missed)
- Benign wrongly predicted as malignant

## Repository Structure

```
breast-cancer-ann/
├── breast_cancer_ann.ipynb   # Notebook version (run in Colab or Jupyter)
├── breast_cancer_ann.py      # Script version
├── requirements.txt          # Python dependencies
├── images/                   # Figures used in this README
└── README.md
```

## How to Run

### Option 1: Google Colab (easiest, no installation)

1. Open [colab.research.google.com](https://colab.research.google.com).
2. Choose **File > Upload notebook** and upload `breast_cancer_ann.ipynb`.
3. Click **Runtime > Run all**.

### Option 2: Run locally

TensorFlow needs a supported Python version (3.10, 3.11 or 3.12 recommended).

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/breast-cancer-ann.git
cd breast-cancer-ann

# 2. Create and activate a virtual environment (Windows PowerShell)
py -3.12 -m venv tf
.\tf\Scripts\Activate.ps1

# On Mac/Linux:
# python3 -m venv tf
# source tf/bin/activate

# 3. Install the dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Run the script
python breast_cancer_ann.py
```

To use the notebook locally, also run `python -m pip install jupyter ipykernel`, then open `breast_cancer_ann.ipynb` in Jupyter or VS Code and select the `tf` environment as the kernel.

## Technologies Used

- Python
- TensorFlow / Keras
- scikit-learn
- pandas and NumPy
- Matplotlib and Seaborn

## Limitations

- The dataset is small (569 records), so results can vary slightly between runs and machines.
- The model learns only from numerical measurements, not from medical images.
- It was evaluated on a single train/test split, without cross-validation.
- It has not been validated on real clinical data and is for learning purposes only.

## Future Improvements

- Use k-fold cross-validation for a more reliable estimate.
- Tune hyperparameters (layer sizes, dropout rate, learning rate).
- Compare with other models such as Random Forest and SVM.
- Add feature importance analysis.
- Extend to image-based classification with a CNN on a histopathology image dataset.
