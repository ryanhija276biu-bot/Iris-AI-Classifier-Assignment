# Machine Learning Classification Projects

This repository contains various machine learning classification projects, including synthetic data generation and species classification using the Iris dataset.

## 1. Synthetic Dataset Generator
This utility generates a CSV dataset for binary classification with two numerical features and one response variable (0 or 1).

### Features
- Generates `Feature_1` and `Feature_2` as random floating-point numbers.
- Generates `Response` as a binary target (0 or 1).
- Configurable number of rows.

### Usage
Run the following command in PowerShell:

```powershell
.\GenerateDataset.ps1 -RowCount 100 -OutputPath "dataset.csv"
```

## 2. Iris Species Classification Model
A multi-class classification model developed to identify Iris species (*Iris setosa*, *Iris versicolor*, and *Iris virginica*) based on sepal and petal measurements.

### Features
- **80/20 Split:** Automated training and testing data partitioning.
- **Learning Visualization:** Plots weight (W) adjustments and loss reduction over iterations.
- **Confusion Matrix:** Evaluates performance on the 20% test data.
- **Trial and Error:** Explicitly demonstrates the iterative optimization process.

### Usage
Run the Python script:

```bash
python iris_classification.py
```

### Requirements
- Python 3.x
- NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn

## Documentation
- [PRD: Iris Species Classification Model](PRD_Iris_Classification.md)
- [PRD: Binary Classification Model](PRD_Classification_Model.md)
