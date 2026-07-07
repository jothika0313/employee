import pickle
import pandas as pd

# Load model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Sample input
sample = pd.DataFrame({
    "Age": [35],
    "Department": ["Sales"],
    "JobRole": ["Sales Executive"],
    "MonthlyIncome": [5000],
    "JobSatisfaction": [3],
    "OverTime": ["Yes"],
    "YearsAtCompany": [5],
    "DistanceFromHome": [10],
    "Education": [3]
})

prediction = model.predict(sample)

print("Prediction:", prediction[0])
