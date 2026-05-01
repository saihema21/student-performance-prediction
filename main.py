import pandas as pd
import numpy as np
import os

# Create data folder if not exists
os.makedirs("data", exist_ok=True)

np.random.seed(42)

n = 500  # number of students

# Generate student data
data = pd.DataFrame({
    "attendance": np.random.randint(50, 100, n),
    "study_hours": np.random.randint(1, 10, n),
    "quiz_score": np.random.randint(40, 100, n),
    "assignment_score": np.random.randint(40, 100, n)
})

# Create final score (logic)
data["final_score"] = (
    data["attendance"] * 0.2 +
    data["study_hours"] * 2 +
    data["quiz_score"] * 0.3 +
    data["assignment_score"] * 0.5
)

# Create pass/fail column
data["pass"] = data["final_score"].apply(lambda x: 1 if x > 60 else 0)

# Save dataset
data.to_csv("data/students.csv", index=False)

print("✅ Dataset created successfully!")
print(data.head())
# ==============================
# STEP 3: MODEL TRAINING
# ==============================

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv("data/students.csv")

# Features & Target
X = df.drop(["pass", "final_score"], axis=1)
y = df["pass"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/model.pkl")

print("✅ Model trained and saved!")
# ==============================
# LOAD & TEST MODEL
# ==============================

loaded_model = joblib.load("models/model.pkl")

sample = pd.DataFrame([{
    "attendance": 80,
    "study_hours": 6,
    "quiz_score": 70,
    "assignment_score": 75
}])

prediction = loaded_model.predict(sample)

print("✅ Test Prediction:", prediction[0])

# ==============================
# STEP 4: MODEL EVALUATION
# ==============================

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

y_pred = model.predict(X_test)

print("\n📊 MODEL PERFORMANCE")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ==============================
# STEP 5: VISUALIZATION
# ==============================

import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("images", exist_ok=True)

# Graph 1: Study Hours vs Final Score
plt.figure()
plt.scatter(df["study_hours"], df["final_score"])
plt.xlabel("Study Hours")
plt.ylabel("Final Score")
plt.title("Study Hours vs Performance")
plt.savefig("images/study_vs_score.png")
plt.show()

# Graph 2: Pass/Fail Count
plt.figure()
sns.countplot(x=df["pass"])
plt.title("Pass vs Fail Distribution")
plt.savefig("images/pass_fail.png")
plt.show()

print("📊 Graphs saved in images folder!")