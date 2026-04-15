# PRD: Iris Species Classification Model

## 1. Objective
Develop a machine learning classification model to identify the species of an Iris flower (*Iris setosa*, *Iris versicolor*, and *Iris virginica*) based on its sepal and petal measurements.

## 2. Scope
- **Dataset:** Use the classic Iris flower dataset.
- **Data Preparation:** Implement an 80/20 train-test split.
- **Model Selection:** Build a classifier (e.g., Logistic Regression or Multi-layer Perceptron) capable of multiclass classification.
- **Evaluation:** Inject the 20% test data to evaluate performance and generate a Confusion Matrix.
- **Visualization:** Create a Python script to visualize the "Trial and Error" learning process (Weight adjustments and Loss reduction).

## 3. Functional Requirements

### 3.1 Data Management
- **Dataset Loading:** Load the Iris dataset (typically available via `sklearn.datasets`).
- **Data Splitting:** Divide the dataset into:
  - **Training Set (80%):** Used for model optimization.
  - **Testing Set (20%):** Used for final evaluation.
- **Feature Set:** Sepal length, sepal width, petal length, and petal width.
- **Target:** Species label.

### 3.2 Model Training & Injection
- **Training:** The model must iteratively adjust its weights ($W$) to minimize a loss function.
- **Testing:** After training, "inject" the held-out 20% test data into the model to generate predictions.

### 3.3 Evaluation Metrics
- **Confusion Matrix:** Output a matrix showing true labels vs. predicted labels for the three species.
- **Accuracy:** Overall percentage of correct classifications on the test set.

### 3.4 Visualization (Learning Process)
- **Weight Adjustment Graph:** Plot how the model's weights ($W$) change over training iterations.
- **Loss Curve:** Plot the decrease in Error (Loss) over iterations to demonstrate the "Trial and Error" learning process.

## 4. Technical Stack
- **Language:** Python
- **Libraries:**
  - `Scikit-learn`: Data splitting, preprocessing, and metrics.
  - `Matplotlib`/`Seaborn`: Visualization of results and learning curves.
  - `NumPy`: Numerical operations.

## 5. Success Criteria
- The model achieves high accuracy (typically >90%) on the Iris test set.
- Successful generation of a Confusion Matrix.
- Clear visualization of the training dynamics (Weights and Loss).
- All code and documentation are ready for GitHub.
