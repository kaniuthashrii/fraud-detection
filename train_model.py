# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

print("🔁 Loading data...")
df = pd.read_csv("creditcard.csv")

# Select 10 useful features (including Time and Amount)
features = ['Time', 'Amount', 'V1', 'V2', 'V3', 'V4', 'V10', 'V11', 'V12', 'V14']
X = df[features]
y = df['Class']

# Train/test split
print("🔁 Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
print("🔁 Training model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
print("💾 Saving model to model.pkl...")
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("✅ Model saved!")
