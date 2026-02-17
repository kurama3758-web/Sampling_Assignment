import pandas as pd
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler


# Sampling 1 → Random Undersampling

def sampling1_random_undersampling(df):
    majority = df[df.Class == 0]
    minority = df[df.Class == 1]

    majority_downsampled = resample(
        majority,
        replace=False,
        n_samples=len(minority),
        random_state=42
    )

    balanced_df = pd.concat([majority_downsampled, minority])
    return balanced_df.sample(frac=1, random_state=42)  # shuffle


# Sampling 2 → Random Oversampling

def sampling2_random_oversampling(df):
    majority = df[df.Class == 0]
    minority = df[df.Class == 1]

    minority_upsampled = resample(
        minority,
        replace=True,
        n_samples=len(majority),
        random_state=42
    )

    balanced_df = pd.concat([majority, minority_upsampled])
    return balanced_df.sample(frac=1, random_state=42)


# Sampling 3 → SMOTE

def sampling3_smote(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    sm = SMOTE(random_state=42)
    X_resampled, y_resampled = sm.fit_resample(X, y)

    balanced_df = pd.concat(
        [pd.DataFrame(X_resampled), pd.DataFrame(y_resampled, columns=["Class"])],
        axis=1
    )

    return balanced_df.sample(frac=1, random_state=42)


# Sampling 4 → RandomUnderSampler (imblearn version)

def sampling4_imblearn_undersample(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    rus = RandomUnderSampler(random_state=42)
    X_resampled, y_resampled = rus.fit_resample(X, y)

    balanced_df = pd.concat(
        [pd.DataFrame(X_resampled), pd.DataFrame(y_resampled, columns=["Class"])],
        axis=1
    )

    return balanced_df.sample(frac=1, random_state=42)


# Sampling 5 → RandomOverSampler
def sampling5_imblearn_oversample(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    ros = RandomOverSampler(random_state=42)
    X_resampled, y_resampled = ros.fit_resample(X, y)

    balanced_df = pd.concat(
        [pd.DataFrame(X_resampled), pd.DataFrame(y_resampled, columns=["Class"])],
        axis=1
    )

    return balanced_df.sample(frac=1, random_state=42)
