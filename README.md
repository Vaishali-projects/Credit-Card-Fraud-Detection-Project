Credit Card Fraud Detection Project
This project is an end-to-end machine learning solution for detecting fraudulent credit card transactions. It uses a real-world dataset from Kaggle to train a Random Forest model that can predict whether a transaction is legitimate or fraudulent with high accuracy.

The project demonstrates a complete data science workflow, including data exploration, preprocessing, handling class imbalance with SMOTE, model training, and evaluation. The final trained model is saved and can be used for inference on new, unseen data.

Key Features
Data Analysis & Visualization: In-depth exploratory data analysis (EDA) to understand the dataset's characteristics.

Data Preprocessing: Scaling of Time and Amount features to prepare the data for modeling.

Handling Imbalanced Data: Utilizes the SMOTE (Synthetic Minority Over-sampling Technique) to address the severe class imbalance in the dataset.

Model Training: Trains and compares three different models: Logistic Regression, Decision Tree, and Random Forest.

Robust Evaluation: Evaluates models using metrics appropriate for imbalanced datasets, such as the Classification Report (Precision, Recall, F1-Score) and the Precision-Recall Curve.

Model Persistence: The best-performing model is saved using joblib for easy reuse.

Inference Script: Includes a separate script (check_real_fraud.py) to demonstrate how to load the saved model and make predictions on new data.

How to Run This Project
To get this project up and running on your local machine, follow these steps.

Prerequisites
Python 3.6+

Pip (Python package installer)

1. Clone the Repository
First, clone this repository to your local machine using the following command:

git clone [https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git)
cd YOUR_REPOSITORY_NAME

2. Install Dependencies
Install all the required Python libraries by running the following command in your terminal:

pip install -r requirements.txt

3. Download the Dataset
The dataset used for this project is not included in the repository due to its size. You must download it from the official Kaggle page:

Dataset: Credit Card Fraud Detection on Kaggle

Action: Download the creditcard.csv file.

IMPORTANT: Place the creditcard.csv file directly inside the project folder you just cloned.

4. Run the Project Scripts
You can now run the two main Python scripts:

A) To train the model from scratch:
This will run the entire pipeline: load data, preprocess, train, evaluate, and save the model as fraud_detection_model.joblib.

python fraud_detector.py

B) To test the saved model on a real fraud case:
This script loads the pre-trained fraud_detection_model.joblib and uses it to predict a known fraudulent transaction from the dataset.

python check_real_fraud.py

You should see an output confirming that the model successfully identified the transaction as fraudulent.