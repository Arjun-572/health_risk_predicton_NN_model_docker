import pandas as pd
import random

# Number of rows you want to generate
num_samples = 1000

data = {
    "sleep": [],
    "smoking": [],
    "alcohol": [],
    "bad_habits": [],
    "exercise": [],
    "risk": []
}

for _ in range(num_samples):
    # Random yes/no for each habit
    sleep = random.choice(["yes", "no"])
    smoking = random.choice(["yes", "no"])
    alcohol = random.choice(["yes", "no"])
    bad_habits = random.choice(["yes", "no"])
    exercise = random.choice(["yes", "no"])
    
    # Simple logic for risk:
    # More bad habits → higher chance of "high" risk
    risk_score = 0
    if sleep == "no": risk_score += 1
    if smoking == "yes": risk_score += 2
    if alcohol == "yes": risk_score += 1
    if bad_habits == "yes": risk_score += 1
    if exercise == "no": risk_score += 1

    risk = "high" if risk_score >= 3 else "low"
    
    # Append to dictionary
    data["sleep"].append(sleep)
    data["smoking"].append(smoking)
    data["alcohol"].append(alcohol)
    data["bad_habits"].append(bad_habits)
    data["exercise"].append(exercise)
    data["risk"].append(risk)

# Convert to DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv("health_data.csv", index=False)
print("✅ Synthetic dataset created: health_data.csv")
print(df.head())
