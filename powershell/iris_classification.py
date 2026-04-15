import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score

def train_and_visualize():
    # 1. Load the dataset
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    # 2. Split the dataset: 80% Training and 20% Testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Prepare for manual training (Softmax Regression / Multinomial Logistic Regression)
    # y needs to be one-hot encoded for cross-entropy loss
    n_samples, n_features = X_train_scaled.shape
    n_classes = len(np.unique(y))
    
    Y_train_oh = np.eye(n_classes)[y_train]
    
    # Initialize weights (W) and bias (b)
    W = np.random.randn(n_features, n_classes) * 0.01
    b = np.zeros(n_classes)
    
    learning_rate = 0.1
    iterations = 500
    
    loss_history = []
    weights_history = [] # Store mean of absolute weights for visualization

    print(f"Starting training for {iterations} iterations (Trial and Error)...")

    # 3. Training loop (Trial and Error)
    for i in range(iterations):
        # Forward pass: Softmax
        scores = np.dot(X_train_scaled, W) + b
        exp_scores = np.exp(scores)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        
        # Calculate Cross-Entropy Loss
        loss = -np.mean(np.log(probs[np.arange(n_samples), y_train]))
        loss_history.append(loss)
        
        # Save current state of weights (using mean of absolute values for simplicity in 2D plot)
        weights_history.append(np.mean(np.abs(W), axis=1))
        
        # Backward pass: Gradients
        dscores = probs
        dscores[np.arange(n_samples), y_train] -= 1
        dscores /= n_samples
        
        dW = np.dot(X_train_scaled.T, dscores)
        db = np.sum(dscores, axis=0)
        
        # 5. Update weights (W) and bias (b) - Weight adjustment
        W -= learning_rate * dW
        b -= learning_rate * db
        
        if (i + 1) % 50 == 0:
            print(f"Iteration {i+1}/{iterations} - Loss: {loss:.4f}")

    # 4. Inject the 20% test data into the machine (Prediction)
    test_scores = np.dot(X_test_scaled, W) + b
    y_pred = np.argmax(test_scores, axis=1)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTraining Complete.")
    print(f"Accuracy on Test Set: {accuracy * 100:.2f}%")

    # 4. Output the results using a Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Visualization
    plt.figure(figsize=(15, 5))

    # Subplot 1: Loss Reduction
    plt.subplot(1, 3, 1)
    plt.plot(loss_history, color='red', lw=2)
    plt.title('Trial and Error: Loss Reduction')
    plt.xlabel('Iterations')
    plt.ylabel('Loss (Error)')
    plt.grid(True, alpha=0.3)

    # Subplot 2: Weight Adjustments
    plt.subplot(1, 3, 2)
    weights_history = np.array(weights_history)
    for f_idx in range(n_features):
        plt.plot(weights_history[:, f_idx], label=f'Feature {f_idx}')
    plt.title('Weight (W) Adjustments')
    plt.xlabel('Iterations')
    plt.ylabel('Mean Absolute Weight')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Subplot 3: Confusion Matrix
    plt.subplot(1, 3, 3)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Final Results: Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')

    plt.tight_layout()
    plt.savefig('iris_learning_results.png')
    print("Results saved to 'iris_learning_results.png'")

if __name__ == "__main__":
    train_and_visualize()
