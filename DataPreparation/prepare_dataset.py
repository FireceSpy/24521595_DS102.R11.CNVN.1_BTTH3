import json
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT_DIR / "Data" / "Raw" / "weather_raw.csv"

PROCESSED_DIR = ROOT_DIR / "Data" / "Processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. DATA CONFIGURATION
# ==========================================

WEATHER_FEATURES = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "cloud_cover_mean",
    "pressure_msl_mean",
    "shortwave_radiation_sum"
]

TARGET_COLUMN = "temperature_next_day"

TRAIN_END = pd.Timestamp("2024-12-31")
VAL_START = pd.Timestamp("2025-01-01")
VAL_END = pd.Timestamp("2025-06-30")
TEST_START = pd.Timestamp("2025-07-01")


# ==========================================
# 3. LOAD RAW DATA
# ==========================================

def load_data():

    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find dataset: {RAW_PATH}"
        )

    df = pd.read_csv(RAW_PATH)

    print("========== RAW DATA ==========")
    print("Shape:", df.shape)

    return df


# ==========================================
# 4. CHECK DATA
# ==========================================

def validate_data(df):

    required_columns = [
        "city",
        "date",
        "temperature_2m_mean",
        *WEATHER_FEATURES
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Convert date
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    if df["date"].isnull().any():
        raise ValueError("Invalid date values found.")

    # Convert weather variables to numeric
    for col in WEATHER_FEATURES:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if df[WEATHER_FEATURES].isnull().any().any():
        raise ValueError(
            "Missing or invalid weather feature values found."
        )

    # Check duplicate city-date
    duplicate_count = df.duplicated(
        subset=["city", "date"]
    ).sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Found {duplicate_count} duplicate city-date rows."
        )

    # Sort by city and date
    df = df.sort_values(
        by=["city", "date"]
    ).reset_index(drop=True)

    # Check consecutive days
    for city, group in df.groupby("city"):

        date_diff = group["date"].diff().dropna()

        if not (date_diff == pd.Timedelta(days=1)).all():

            raise ValueError(
                f"Missing or irregular dates in {city}."
            )

    print("\n[CHECK] Dataset validation passed.")

    print("Cities:", df["city"].nunique())

    print("Missing values:", int(df.isnull().sum().sum()))

    print("Duplicate rows:", int(df.duplicated().sum()))

    return df


# ==========================================
# 5. CREATE TARGET VARIABLE
# ==========================================

def create_target(df):

    df = df.copy()

    grouped = df.groupby(
        "city",
        sort=False
    )

    # Get temperature of the next day
    df[TARGET_COLUMN] = grouped[
        "temperature_2m_mean"
    ].shift(-1)

    # Get the actual date of the target
    df["target_date"] = grouped[
        "date"
    ].shift(-1)

    # Remove the last row of each city
    # because its next-day temperature is unknown
    df = df.dropna(
        subset=[TARGET_COLUMN, "target_date"]
    ).copy()

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(float)

    print("\n========== TARGET CREATION ==========")

    print("Rows after target creation:", len(df))

    print("Target column:", TARGET_COLUMN)

    print("Target description:")

    print(df[TARGET_COLUMN].describe())

    return df


# ==========================================
# 6. CREATE SEASONAL FEATURES
# ==========================================

def create_seasonal_features(df):

    df = df.copy()

    # Use target date because we predict
    # the temperature of the next day
    target_day = df["target_date"].dt.day_of_year

    days_in_year = np.where(
        df["target_date"].dt.is_leap_year,
        366,
        365
    )

    angle = (
        2 * np.pi * (target_day - 1)
        / days_in_year
    )

    df["day_of_year_sin"] = np.sin(angle)

    df["day_of_year_cos"] = np.cos(angle)

    return df


# ==========================================
# 7. CREATE FEATURE MATRIX
# ==========================================

def create_features(df):

    df = df.copy()

    # Encode city using One-Hot Encoding
    city_categories = sorted(
        df["city"].unique()
    )

    city_values = pd.Categorical(
        df["city"],
        categories=city_categories
    )

    city_dummies = pd.get_dummies(
        pd.Series(city_values, index=df.index),
        prefix="city",
        drop_first=True,
        dtype=int
    )

    # Combine numerical and encoded features
    X = pd.concat(
        [
            df[WEATHER_FEATURES + [
                "day_of_year_sin",
                "day_of_year_cos"
            ]],
            city_dummies
        ],
        axis=1
    )

    y = df[[TARGET_COLUMN]].copy()

    if X.isnull().any().any() or y.isnull().any().any():
        raise ValueError("Missing values found in X or y.")

    print("\n========== FEATURE INFORMATION ==========")

    print("Number of features:", X.shape[1])

    print("Feature columns:")

    print(X.columns.tolist())

    print("\nX shape:", X.shape)

    print("y shape:", y.shape)

    return X, y


# ==========================================
# 8. SPLIT DATA BY TARGET DATE
# ==========================================

def split_data(df, X, y):

    target_dates = df["target_date"]

    train_mask = target_dates <= TRAIN_END

    val_mask = (
        (target_dates >= VAL_START)
        & (target_dates <= VAL_END)
    )

    test_mask = target_dates >= TEST_START

    splits = {
        "train": train_mask,
        "val": val_mask,
        "test": test_mask
    }

    summary = []

    for split_name, mask in splits.items():

        X_part = X.loc[mask].reset_index(drop=True)

        y_part = y.loc[mask].reset_index(drop=True)

        metadata = df.loc[mask]

        X_part.to_csv(
            PROCESSED_DIR / f"X_{split_name}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        y_part.to_csv(
            PROCESSED_DIR / f"y_{split_name}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        summary.append({
            "split": split_name,
            "rows": len(X_part),
            "features": X_part.shape[1],
            "cities": metadata["city"].nunique(),
            "input_start": metadata["date"].min(),
            "input_end": metadata["date"].max(),
            "target_start": metadata["target_date"].min(),
            "target_end": metadata["target_date"].max()
        })

        print(
            f"\n{split_name.upper()} SET:",
            X_part.shape,
            y_part.shape
        )

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        PROCESSED_DIR / "split_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return summary_df, splits


# ==========================================
# 9. SAVE PROCESSED DATASET
# ==========================================

def save_processed_data(df, X):

    df.to_csv(
        PROCESSED_DIR / "weather_regression.csv",
        index=False,
        encoding="utf-8-sig"
    )

    feature_info = {
        "features": X.columns.tolist(),
        "target": TARGET_COLUMN,
        "weather_model": "ERA5",
        "target_description": (
            "Mean temperature of the next day"
        )
    }

    with open(
        PROCESSED_DIR / "feature_info.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            feature_info,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n[SAVED] Processed dataset and feature information.")


# ==========================================
# 10. MAIN
# ==========================================

def main():

    # Load
    df = load_data()

    # Validate
    df = validate_data(df)

    # Create target
    df = create_target(df)

    # Create seasonal features
    df = create_seasonal_features(df)

    # Save full processed dataset
    # before creating model feature matrix
    X, y = create_features(df)

    save_processed_data(df, X)

    # Split
    summary, splits = split_data(df, X, y)

    print("\n========== FINAL SPLIT SUMMARY ==========")

    print(summary.to_string(index=False))

    print("\nTotal rows:", len(df))

    print("\n[COMPLETED] Data preparation finished!")


if __name__ == "__main__":
    main()