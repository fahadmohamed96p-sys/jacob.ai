import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# =========================
# LOAD CROP DATASET
# =========================

df = pd.read_csv(
    r"C:\Users\fahad mohamed\Downloads\jacob.ai\data\Crop_recommendation (1).csv"
)

# =========================
# FEATURES
# =========================

X = df.drop("label", axis=1)

# =========================
# TARGET
# =========================

y = df["label"]

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# MODEL
# =========================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# =========================
# TRAIN
# =========================

model.fit(X_train, y_train)

# =========================
# PREDICT
# =========================

pred = model.predict(X_test)

# =========================
# ACCURACY
# =========================

accuracy = accuracy_score(y_test, pred)

print(f"Accuracy: {accuracy * 100:.2f}%")

# =========================
# CREATE MODELS FOLDER
# =========================

os.makedirs(
    r"C:\Users\fahad mohamed\Downloads\jacob.ai\models",
    exist_ok=True
)

# =========================
# SAVE MODEL
# =========================

joblib.dump(
    model,
    r"C:\Users\fahad mohamed\Downloads\jacob.ai\models\crop_model.pkl"
)

print("Model saved successfully!")