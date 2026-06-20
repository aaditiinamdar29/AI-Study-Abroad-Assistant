import pandas as pd
import numpy as np

# Reproducibility
np.random.seed(42)

n = 5000

# Generate Features
cgpa = np.round(np.random.uniform(5.5, 10.0, n), 2)
ielts = np.round(np.random.uniform(5.0, 9.0, n), 1)
gre = np.random.randint(260, 341, n)
research_papers = np.random.randint(0, 11, n)
work_experience = np.round(np.random.uniform(0, 10, n), 1)

# Create realistic admission probability
admission_probability = (
    (cgpa / 10) * 40 +
    (ielts / 9) * 20 +
    ((gre - 260) / 80) * 25 +
    (research_papers / 10) * 10 +
    (work_experience / 10) * 5 +
    np.random.normal(0, 5, n)
)

admission_probability = np.clip(
    admission_probability,
    0,
    100
)

# Create DataFrame
df = pd.DataFrame({
    "CGPA": cgpa,
    "IELTS": ielts,
    "GRE": gre,
    "Research_Papers": research_papers,
    "Work_Experience": work_experience,
    "Admission_Probability": np.round(admission_probability, 2)
})

# Save CSV
df.to_csv("admission_dataset.csv", index=False)

print(df.head())
print("\nDataset saved as admission_dataset.csv")