# ===============================
# Import required libraries
# ===============================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ===============================
# Load the CSV file
# ===============================
data = pd.read_csv("data.csv")

# Display dataset
print("Dataset:\n", data)

# ===============================
# Basic Data Analysis
# ===============================

# Calculate average values
average_age = data["Age"].mean()
average_study_hours = data["Study_Hours"].mean()
average_exam_score = data["Exam_Score"].mean()

print("\nAverage Age:", round(average_age, 2))
print("Average Study Hours:", round(average_study_hours, 2))
print("Average Exam Score:", round(average_exam_score, 2))

# ===============================
# Visualization 1: Bar Chart
# ===============================
plt.figure()
plt.bar(data["Name"], data["Exam_Score"])
plt.xlabel("Students")
plt.ylabel("Exam Score")
plt.title("Exam Scores of Students")
plt.show()

# ===============================
# Visualization 2: Scatter Plot
# ===============================
plt.figure()
plt.scatter(data["Study_Hours"], data["Exam_Score"])
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.title("Study Hours vs Exam Score")
plt.show()

# ===============================
# Visualization 3: Heatmap
# ===============================

# Correlation matrix
correlation_matrix = data.corr(numeric_only=True)

plt.figure()
sns.heatmap(correlation_matrix, annot=True)
plt.title("Correlation Heatmap")
plt.show()
