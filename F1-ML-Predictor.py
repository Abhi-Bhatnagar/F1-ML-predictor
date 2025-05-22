import os
import fastf1
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt



# Ensure the cache directory exists
cache_dir = "f1_cache"
if not os.path.exists(cache_dir):
    os.makedirs(cache_dir)

# Enable FastF1 caching
fastf1.Cache.enable_cache(cache_dir)

# Load FastF1 2024 Australian GP race session
session_2024 = fastf1.get_session(2024, "Miami", "R")
session_2024.load()

# Extract lap times
laps_2024 = session_2024.laps[["Driver", "LapTime"]].copy()
laps_2024.dropna(subset=["LapTime"], inplace=True)
laps_2024["LapTime (s)"] = laps_2024["LapTime"].dt.total_seconds()

# 2025 Qualifying Data Miami GP

qualifying_2025 = pd.DataFrame({
    "Driver": [
        "Max Verstappen", "Lando Norris", "Andrea Kimi Antonelli", "Oscar Piastri",
        "George Russell", "Carlos Sainz Jr.", "Alexander Albon", "Charles Leclerc",
        "Esteban Ocon", "Yuki Tsunoda", "Isack Hadjar", "Lewis Hamilton",
        "Gabriel Bortoleto", "Jack Doohan", "Liam Lawson", "Nico Hülkenberg",
        "Fernando Alonso", "Pierre Gasly", "Lance Stroll", "Oliver Bearman"
    ],
    "QualifyingTime (s)": [
        86.204, 86.269, 86.271, 86.375,
        86.385, 86.569, 86.682, 86.754,
        86.824, 86.943, 86.987, 87.006,
        87.151, 87.186, 87.363, 87.473,
        87.604, 87.710, 87.830, 87.999
    ]
})

# Map full names to FastF1 3-letter codes
driver_mapping = {
    "Oscar Piastri": "PIA", "George Russell": "RUS", "Lando Norris": "NOR", "Max Verstappen": "VER",
    "Lewis Hamilton": "HAM", "Charles Leclerc": "LEC", "Isack Hadjar": "HAD", "Andrea Kimi Antonelli": "ANT",
    "Yuki Tsunoda": "TSU", "Alexander Albon": "ALB", "Esteban Ocon": "OCO", "Nico Hülkenberg": "HUL",
    "Fernando Alonso": "ALO", "Lance Stroll": "STR", "Carlos Sainz Jr.": "SAI", "Pierre Gasly": "GAS",
    "Oliver Bearman": "BEA", "Jack Doohan": "DOO", "Gabriel Bortoleto": "BOR", "Liam Lawson": "LAW"
}

qualifying_2025["DriverCode"] = qualifying_2025["Driver"].map(driver_mapping)

# Merge 2025 Qualifying Data with 2024 Race Data
merged_data = qualifying_2025.merge(laps_2024, left_on="DriverCode", right_on="Driver")

# Use only "QualifyingTime (s)" as a feature
X = merged_data[["QualifyingTime (s)"]]
y = merged_data["LapTime (s)"]

if X.shape[0] == 0:
    raise ValueError("Dataset is empty after preprocessing. Check data sources!")

# Train Gradient Boosting Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=39)
model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=39)
model.fit(X_train, y_train)

# Predict using 2025 qualifying times
predicted_lap_times = model.predict(qualifying_2025[["QualifyingTime (s)"]])
qualifying_2025["PredictedRaceTime (s)"] = predicted_lap_times

# Rank drivers by predicted race time
qualifying_2025 = qualifying_2025.sort_values(by="PredictedRaceTime (s)")

# Print final predictions
print("\n🏁 Predicted 2025 Chinese GP Winner with no Change in ML Model🏁\n")
print(qualifying_2025[["Driver", "PredictedRaceTime (s)"]])

# Evaluate Model
y_pred = model.predict(X_test)
print(f"\n🔍 Model Error (MAE): {mean_absolute_error(y_test, y_pred):.2f} seconds")

# Evaluate R^2 score to evaluate model effectiveness
r2 = r2_score(y_test, y_pred)
print(f"🔍 Model R² Score: {r2:.2f}")

#visualise findings
plt.figure(figsize=(10, 6))
plt.barh(qualifying_2025["Driver"], qualifying_2025["PredictedRaceTime (s)"], color="skyblue")
plt.xlabel("Predicted Race Time (s)")
plt.ylabel("Driver")
plt.title("Predicted Race Times for 2025 Chinese GP")
plt.gca().invert_yaxis()
plt.show()