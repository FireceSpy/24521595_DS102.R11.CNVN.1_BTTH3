import json
from pathlib import Path

import requests
import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT_DIR / "Data" / "Raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://archive-api.open-meteo.com/v1/archive"

CITY = "Hanoi"
COUNTRY = "Vietnam"

LATITUDE = 21.0285
LONGITUDE = 105.8542

START_DATE = "2022-01-01"
END_DATE = "2025-12-31"


# ==========================================
# 2. WEATHER VARIABLES
# ==========================================

DAILY_VARIABLES = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "cloud_cover_mean",
    "pressure_msl_mean",
    "shortwave_radiation_sum"
]


# ==========================================
# 3. REQUEST HISTORICAL WEATHER DATA
# ==========================================

def fetch_weather_data():

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,

        "start_date": START_DATE,
        "end_date": END_DATE,

        "daily": ",".join(DAILY_VARIABLES),

        "timezone": "auto",

        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",

        "models": "era5"
    }

    print("Connecting to Open-Meteo API...")

    response = requests.get(
        API_URL,
        params=params,
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    if "daily" not in data:
        raise ValueError(
            "API response does not contain daily weather data."
        )

    print("[SUCCESS] API connection completed!")

    return data


# ==========================================
# 4. SAVE RAW JSON RESPONSE
# ==========================================

def save_raw_json(data):

    output_path = RAW_DIR / "hanoi_raw_response.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("[SAVED]", output_path)


# ==========================================
# 5. CONVERT JSON TO DATAFRAME
# ==========================================

def convert_to_dataframe(data):

    daily_data = data["daily"]

    df = pd.DataFrame(daily_data)

    # Rename date column
    df = df.rename(
        columns={"time": "date"}
    )

    # Add city information
    df.insert(0, "city", CITY)
    df.insert(1, "country", COUNTRY)

    # Store requested coordinates
    df.insert(2, "requested_latitude", LATITUDE)
    df.insert(3, "requested_longitude", LONGITUDE)

    # Store actual coordinates returned by API
    df.insert(4, "latitude", data.get("latitude"))
    df.insert(5, "longitude", data.get("longitude"))

    # Convert date column
    df["date"] = pd.to_datetime(df["date"])

    return df


# ==========================================
# 6. SAVE CSV
# ==========================================

def save_csv(df):

    output_path = RAW_DIR / "hanoi_weather_raw.csv"

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("[SAVED]", output_path)


# ==========================================
# 7. DISPLAY DATA INFORMATION
# ==========================================

def inspect_data(df, data):

    print("\n========== DATASET INFORMATION ==========")

    print("City:", CITY)
    print("Country:", COUNTRY)

    print("API timezone:", data.get("timezone"))
    print("API elevation:", data.get("elevation"))

    print("Number of rows:", len(df))
    print("Number of columns:", len(df.columns))

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\n========== WEATHER STATISTICS ==========")

    print(df[DAILY_VARIABLES].describe())

    print("\n========== API UNITS ==========")

    print(data.get("daily_units", {}))


# ==========================================
# 8. MAIN
# ==========================================

def main():

    try:

        data = fetch_weather_data()

        save_raw_json(data)

        df = convert_to_dataframe(data)

        save_csv(df)

        inspect_data(df, data)

        print("\n[COMPLETED] Weather data collection test!")

    except requests.exceptions.Timeout:

        print("[ERROR] API request timed out.")

    except requests.exceptions.ConnectionError:

        print("[ERROR] Cannot connect to Open-Meteo.")

    except requests.exceptions.HTTPError as error:

        print("[ERROR] HTTP request failed:", error)

    except Exception as error:

        print("[ERROR]", error)


if __name__ == "__main__":
    main()