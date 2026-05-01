# 🎓 Student Performance Prediction System

## 📌 Overview
The Student Performance Prediction System is a Machine Learning project that predicts whether a student will pass or fail based on academic and behavioral factors such as attendance, study hours, quiz scores, and assignment performance.

This project demonstrates how predictive analytics can help identify at-risk students and improve educational outcomes.

---

## 🎯 Objective
- Predict student performance (Pass/Fail)
- Identify weak students early
- Provide data-driven insights for improvement

---

## 🚀 Features
- Synthetic dataset generation using NumPy & Pandas
- Data preprocessing and feature selection
- Machine Learning model training (Random Forest)
- Model evaluation (Accuracy, Confusion Matrix)
- Data visualization using graphs
- Real-time prediction using trained model

---

## 🛠️ Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

---

## 📊 Dataset
Since real-world student data is not publicly available, this project uses a **synthetically generated dataset** that simulates real student behavior.

### Features used:
- Attendance
- Study Hours
- Quiz Score
- Assignment Score

---

## 🤖 Model Used
**Random Forest Classifier**

Why?
- Handles non-linear relationships
- Provides high accuracy
- Works well with structured data

---

## 📈 Model Performance
- Accuracy: High (varies per run)
- Evaluated using:
  - Confusion Matrix
  - Classification Report

---

## 📊 Visualizations

### 🔹 Study Hours vs Performance
![Study vs Score](images/study_vs_score.png)

### 🔹 Pass vs Fail Distribution
![Pass Fail](images/pass_fail.png)

---

## ▶️ How to Run the Project

### Step 1: Clone the repository
```bash
git clone https://github.com/yourusername/student-performance-prediction.git

Step 2: Navigate to folder
cd student-performance-prediction
Step 3: Install dependencies
pip install -r requirements.txt
Step 4: Run the project
python main.py


