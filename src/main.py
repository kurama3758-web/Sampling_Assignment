import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Import Models
from models import get_models

# Import All Sampling Methods
from sampling import (
    sampling1_random_undersampling,
    sampling2_random_oversampling,
    sampling3_smote,
    sampling4_imblearn_undersample,
    sampling5_imblearn_oversample
)

# Load Dataset

df = pd.read_csv("../data/Creditcard_data.csv")

# Dictionary of sampling methods
sampling_methods = {
    "Sampling1": sampling1_random_undersampling,
    "Sampling2": sampling2_random_oversampling,
    "Sampling3": sampling3_smote,
    "Sampling4": sampling4_imblearn_undersample,
    "Sampling5": sampling5_imblearn_oversample
}

# Get models
models = get_models()

# Create empty results table
results = pd.DataFrame(index=models.keys(), columns=sampling_methods.keys())


# Loop Through Sampling Methods

for sampling_name, sampling_function in sampling_methods.items():

    print(f"\nRunning {sampling_name}...")

    # Apply Sampling
    balanced_df = sampling_function(df)

    X = balanced_df.drop("Class", axis=1)
    y = balanced_df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Each Model
    for model_name, model in models.items():

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        results.loc[model_name, sampling_name] = round(accuracy, 4)

# Print Final Accuracy Table

print("\n================ FINAL ACCURACY TABLE ================\n")
print(results)


# Save Results to CSV

results.to_csv("../results/accuracy_results.csv")

print("\nResults saved to results/accuracy_results.csv")
