import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --- Step 1: Load your saved "brain" and the original dataset ---
print("Loading the trained model and the original dataset...")
model = joblib.load('fraud_detection_model.joblib')
data = pd.read_csv('creditcard.csv')
print("Model and data loaded successfully!")
print("-" * 30)

# --- Step 2: Recreate the test set with IDENTICAL preprocessing ---
# This is the crucial fix. We must process the data in the exact same
# way as the training script.

# Scale 'Amount' and 'Time' features
scaler = StandardScaler()
data['scaled_amount'] = scaler.fit_transform(data['Amount'].values.reshape(-1, 1))
data['scaled_time'] = scaler.fit_transform(data['Time'].values.reshape(-1, 1))

# Drop original 'Time' and 'Amount' columns
data.drop(['Time', 'Amount'], axis=1, inplace=True)

# Rearrange columns to match the training data structure
scaled_amount = data['scaled_amount']
scaled_time = data['scaled_time']
data.drop(['scaled_amount', 'scaled_time'], axis=1, inplace=True)
data.insert(0, 'scaled_amount', scaled_amount)
data.insert(1, 'scaled_time', scaled_time)


# Now the data has 30 features, just like the model expects.
# Define features (X) and target (y)
X = data.drop('Class', axis=1)
y = data['Class']

# Split data into training and testing sets
# The `random_state=42` ensures we get the exact same train/test split as before.
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Find the first fraudulent transaction in our test set
real_fraud_transaction = X_test[y_test == 1].iloc[0]
print("Found a real fraudulent transaction from the test set.")
print("-" * 30)


# --- Step 3: Use the model to predict on this REAL fraud case ---
# We need to reshape it because the model expects a 2D array
real_fraud_transaction_reshaped = real_fraud_transaction.values.reshape(1, -1)

prediction = model.predict(real_fraud_transaction_reshaped)
prediction_proba = model.predict_proba(real_fraud_transaction_reshaped)

# --- Step 4: Show the result ---
print("Checking the real fraudulent transaction...")
if prediction[0] == 1:
    print("\n>>> RESULT: SUCCESS! The model correctly identified the transaction as FRAUDULENT. <<<")
    print(f"Confidence Score (Probability of Fraud): {prediction_proba[0][1]*100:.2f}%")
else:
    print("\n>>> RESULT: The model INCORRECTLY identified the transaction as legitimate. <<<")
    print(f"Confidence Score (Probability of Fraud): {prediction_proba[0][1]*100:.2f}%")

