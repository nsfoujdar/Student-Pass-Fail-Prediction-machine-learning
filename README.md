# Student-Pass-Fail-Prediction-machine-learning

# PROJECT: Student Pass/Fail Prediction
# MACHINE LEARNING: Classification
# ALGORITHM: Decision Tree Classifier



# STEP 1: Import Required Libraries

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# STEP 2: Create a Raw Dataset
# This dataset contains missing values, incorrect values,
# and duplicate records to simulate real-world data.

data = {
    "StudyHours": [
        2, 5, 7, 1, 8, 4, 6, 3, 9, 2,
        5, 7, 4, 6, -2, 8, None, 3, 5, 7
    ],

    "Attendance": [
        60, 75, 90, 45, 95, 70, 85, 55, 98, 50,
        80, 92, 65, 88, 70, 105, 80, None, 75, 92
    ],

    "PreviousMarks": [
        35, 55, 75, 25, 85, 45, 65, 30, 90, 40,
        60, 80, 50, 70, 40, 88, 65, 35, 55, 80
    ],

    "FinalMarks": [
        30, 55, 80, 20, 90, 45, 70, 25, 95, 35,
        60, 85, 40, 75, 30, 92, 65, 25, 55, 82
    ]
}


# Convert the dictionary into a Pandas DataFrame

df = pd.DataFrame(data)

# Add a duplicate record to simulate a data quality issue

df = pd.concat([df, df.iloc[[0]]], ignore_index=True)


# STEP 3: Explore the Raw Dataset
# Understand the structure and quality of the data.

print("\n========== RAW DATA ==========\n")
print(df.to_string(index=False))

print("\n========== DATA INFORMATION ==========\n")
df.info()

print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========\n")
print(df.duplicated().sum())

print("\n========== STATISTICAL SUMMARY ==========\n")
print(df.describe())


# STEP 4: Data Cleaning
# Remove duplicate records and handle incorrect or missing values.

# Remove duplicate rows

df = df.drop_duplicates()

# Replace negative study hours with missing values

df.loc[df["StudyHours"] < 0, "StudyHours"] = None

# Replace attendance values above 100 with missing values

df.loc[df["Attendance"] > 100, "Attendance"] = None

# Fill missing values using the median of each column

for column in df.columns:
    df[column] = df[column].fillna(df[column].median())


# STEP 5: Create the Target Variable
# Students scoring 40 or more marks are considered Pass.
# Students scoring below 40 marks are considered Fail.

df["Result"] = df["FinalMarks"].apply(
    lambda marks: "Pass" if marks >= 40 else "Fail"
)

print("\n========== CLEANED DATA ==========\n")
print(df.to_string(index=False))

print("\n========== RESULT DISTRIBUTION ==========\n")
print(df["Result"].value_counts())


# STEP 6: Select Features and Target
# Features are the inputs used to make predictions.
# The target is the output we want the model to predict.
# FinalMarks is excluded to prevent target leakage.

X = df[["StudyHours", "Attendance", "PreviousMarks"]]

y = df["Result"]


# STEP 7: Split the Dataset into Training and Testing Sets
# 80% of the data is used for training.
# 20% of the data is used for testing.
# The model will not see the test data during training.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATASET SPLIT ==========\n")

print("Total Records:", len(X))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# STEP 8: Create the Machine Learning Model
# Decision Tree learns patterns from the training data.
# max_depth limits the tree complexity to reduce overfitting.

model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)


# STEP 9: Train the Model
# The model learns the relationship between student features
# and their Pass/Fail outcomes.

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")


# STEP 10: Make Predictions on Test Data
# The trained model predicts results for unseen students.

y_pred = model.predict(X_test)


# STEP 11: Compare Actual and Predicted Results
# This helps us understand how well the model performed.

results = pd.DataFrame({
    "Actual_Result": y_test.values,
    "Predicted_Result": y_pred
})

print("\n========== ACTUAL VS PREDICTED RESULTS ==========\n")
print(results.to_string(index=False))


# STEP 12: Evaluate the Model
# Accuracy measures the percentage of correct predictions.
# Confusion Matrix shows correct and incorrect classifications.
# Classification Report provides precision, recall, and F1-score.

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========\n")

print("Accuracy:", accuracy)

print("\nConfusion Matrix:\n")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=["Fail", "Pass"]
))

print("\nClassification Report:\n")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))


# STEP 13: Predict the Result of a New Student
# Provide new student information to get a prediction.
# This student was not part of the original dataset.

new_student = pd.DataFrame({
    "StudyHours": [6],
    "Attendance": [85],
    "PreviousMarks": [70]
})

# Predict whether the student will Pass or Fail

prediction = model.predict(new_student)

print("\n========== NEW STUDENT PREDICTION ==========\n")

print("Student Details:")
print(new_student.to_string(index=False))

print("\nPredicted Result:", prediction[0])


# STEP 14: Display Prediction Probabilities
# The model estimates the probability of each class.
# These values are model estimates, not guaranteed outcomes.

probabilities = model.predict_proba(new_student)

print("\n========== PREDICTION PROBABILITIES ==========\n")

for class_name, probability in zip(
    model.classes_,
    probabilities[0]
):
    print(f"{class_name}: {probability:.2%}")


# ============================================================
# END OF PROJECT
# ============================================================
