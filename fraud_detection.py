
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, precision_recall_curve, auc
from imblearn.over_sampling import SMOTE
import joblib

print("Libraries imported successfully.")

# -----------------------------------------------------------------------------
# 2. Data Loading and Initial Exploration
# -----------------------------------------------------------------------------
try:
    data = pd.read_csv('creditcard.csv')
    print("Dataset loaded successfully.")
    print("--------------------------------------------------")
    print("First 5 rows of the dataset:")
    print(data.head())
    print("--------------------------------------------------")
    print("Dataset information:")
    data.info()
    print("--------------------------------------------------")
    print("Checking for missing values:")
    print(data.isnull().sum())
    print("--------------------------------------------------")
except FileNotFoundError:
    print("Error: 'creditcard.csv' not found. Please download the dataset and place it in the same directory as the script.")
    exit()

# -----------------------------------------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# -----------------------------------------------------------------------------
print("Starting Exploratory Data Analysis (EDA)...")

# Class distribution
class_distribution = data['Class'].value_counts()
print("Class Distribution:")
print(class_distribution)
print(f"Percentage of fraudulent transactions: {round(class_distribution[1] / class_distribution[0] * 100, 4)}%")

# Visualize class distribution
plt.figure(figsize=(8, 6))
sns.countplot(x='Class', data=data)
plt.title('Class Distribution (0: Non-Fraudulent, 1: Fraudulent)')
plt.xlabel('Class')
plt.ylabel('Number of Transactions')
plt.show()

# Analyze 'Time' and 'Amount' features
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
ax1.hist(data.Time[data.Class == 1], bins=50)
ax1.set_title('Fraudulent Transactions by Time')
ax2.hist(data.Time[data.Class == 0], bins=50)
ax2.set_title('Non-Fraudulent Transactions by Time')
plt.xlabel('Time (seconds)')
plt.ylabel('Number of Transactions')
plt.show()

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
ax1.hist(data.Amount[data.Class == 1], bins=30)
ax1.set_title('Fraudulent Transaction Amounts')
ax2.hist(data.Amount[data.Class == 0], bins=30)
ax2.set_title('Non-Fraudulent Transaction Amounts')
plt.xlabel('Amount')
plt.ylabel('Number of Transactions')
plt.yscale('log') # Use log scale for better visualization
plt.show()

print("EDA completed.")
print("--------------------------------------------------")

# -----------------------------------------------------------------------------
# 4. Data Preprocessing
# -----------------------------------------------------------------------------
print("Starting Data Preprocessing...")

# Scale 'Amount' and 'Time' features
scaler = StandardScaler()
data['scaled_amount'] = scaler.fit_transform(data['Amount'].values.reshape(-1, 1))
data['scaled_time'] = scaler.fit_transform(data['Time'].values.reshape(-1, 1))

# Drop original 'Time' and 'Amount' columns
data.drop(['Time', 'Amount'], axis=1, inplace=True)

# Rearrange columns
scaled_amount = data['scaled_amount']
scaled_time = data['scaled_time']
data.drop(['scaled_amount', 'scaled_time'], axis=1, inplace=True)
data.insert(0, 'scaled_amount', scaled_amount)
data.insert(1, 'scaled_time', scaled_time)

print("Data scaled and preprocessed.")
print("--------------------------------------------------")
print("First 5 rows of the preprocessed dataset:")
print(data.head())
print("--------------------------------------------------")

# -----------------------------------------------------------------------------
# 5. Handling Imbalanced Data
# -----------------------------------------------------------------------------
# Define features (X) and target (y)
X = data.drop('Class', axis=1)
y = data['Class']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Original training set shape: {X_train.shape}")
print(f"Original class distribution in training set: \n{y_train.value_counts()}")
print("--------------------------------------------------")

# Apply SMOTE (Synthetic Minority Over-sampling Technique)
print("Applying SMOTE to handle class imbalance...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print(f"Resampled training set shape: {X_train_resampled.shape}")
print(f"Resampled class distribution in training set: \n{y_train_resampled.value_counts()}")
print("--------------------------------------------------")

# -----------------------------------------------------------------------------
# 6. Model Training and Evaluation
# -----------------------------------------------------------------------------
print("Starting model training and evaluation...")

# Define models to train
models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

# Function to evaluate models
def evaluate_model(name, model, X_test, y_test):
    """
    Evaluates a given model and prints the classification report and confusion matrix.
    Also plots the Precision-Recall curve.
    """
    y_pred = model.predict(X_test)
    print(f"--- {name} ---")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Non-Fraud', 'Fraud'], 
                yticklabels=['Non-Fraud', 'Fraud'])
    plt.title(f'Confusion Matrix for {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

    # Precision-Recall Curve
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'{name} (AUPRC = {pr_auc:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve for {name}')
    plt.legend(loc='best')
    plt.grid(True)
    plt.show()

# Train and evaluate each model
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train_resampled, y_train_resampled)
    evaluate_model(name, model, X_test, y_test)

print("Model training and evaluation completed.")
print("--------------------------------------------------")

# -----------------------------------------------------------------------------
# 7. Model Selection and Saving
# -----------------------------------------------------------------------------
print("Selecting and saving the best model...")

# Based on the evaluation metrics (especially for fraud detection, recall and 
# the AUPRC are very important), Random Forest is often a good choice.
# Let's choose Random Forest as our final model.
best_model = models["Random Forest"]

# Save the model to a file
model_filename = 'fraud_detection_model.joblib'
joblib.dump(best_model, model_filename)

print(f"Best model (Random Forest) saved as '{model_filename}'")
print("--------------------------------------------------")

# -----------------------------------------------------------------------------
# 8. Loading and Using the Saved Model (Example)
# -----------------------------------------------------------------------------
print("Loading the saved model for a prediction example...")

# Load the model from the file
loaded_model = joblib.load(model_filename)

# Create a sample transaction (using the first row of the test set as an example)
sample_transaction = X_test.iloc[0].values.reshape(1, -1)
actual_class = y_test.iloc[0]

# Make a prediction
prediction = loaded_model.predict(sample_transaction)
prediction_proba = loaded_model.predict_proba(sample_transaction)

print(f"Sample Transaction Data: {sample_transaction}")
print(f"Actual Class: {'Fraud' if actual_class == 1 else 'Non-Fraud'}")
print(f"Predicted Class: {'Fraud' if prediction[0] == 1 else 'Non-Fraud'}")
print(f"Prediction Probability (Non-Fraud, Fraud): {prediction_proba}")
print("--------------------------------------------------")

print("Project execution finished.")
# =============================================================================
# End of Script
# =============================================================================
