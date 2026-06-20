import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

df = pd.read_csv("admission_dataset.csv")

X = df[
    [
        "CGPA",
        "IELTS",
        "GRE",
        "Research_Papers",
        "Work_Experience"
    ]
]

y = df["Admission_Probability"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

model.fit(X_train, y_train)

joblib.dump(model, "admission_predictor.pkl")

print("Model saved successfully!")