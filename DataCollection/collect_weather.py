import json
import time
from pathlib import Path

import requests
import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT_DIR / "Data" / "Raw"

RAW_DIR.mkdir(
    parents=True,
    exist_ok=True
)

API_URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = "2022-01-01"
END_DATE = "2025-12-31"

WEATHER_MODEL = "era5"

# Delay between requests
REQUEST_DELAY = 1


# ==========================================
# 2. CITY CONFIGURATION
# ==========================================

CITIES = [
    {
        "city": "Hanoi",
        "country": "Vietnam",
        "latitude": 21.0285,
        "longitude": 105.8542
    },
    {
        "city": "Ho Chi Minh City",
        "country": "Vietnam",
        "latitude": 10.8231,
        "longitude": 106.6297
    },
    {
        "city": "New York",
        "country": "United States",
        "latitude": 40.7128,
        "longitude": -74.0060
    },
    {
        "city": "Los Angeles",
        "country": "United States",
        "latitude": 34.0522,
        "longitude": -118.2437
    },
    {
        "city": "London",
        "country": "United Kingdom",
        "latitude": 51.5072,
        "longitude": -0.1276
    },
    {
        "city": "Paris",
        "country": "France",
        "latitude": 48.8566,
        "longitude": 2.3522
    },
    {
        "city": "Berlin",
        "country": "Germany",
        "latitude": 52.5200,
        "longitude": 13.4050
    },
    {
        "city": "Tokyo",
        "country": "Japan",
        "latitude": 35.6762,
        "longitude": 139.6503
    },
    {
        "city": "Seoul",
        "country": "South Korea",
        "latitude": 37.5665,
        "longitude": 126.9780
    },
    {
        "city": "Sydney",
        "country": "Australia",
        "latitude": -33.8688,
        "longitude": 151.2093
    }
]


# ==========================================
# 3. WEATHER VARIABLES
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
# 4. FETCH WEATHER DATA
# ==========================================

def fetch_weather_data(city):

    params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],

        "start_date": START_DATE,
        "end_date": END_DATE,

        "daily": ",".join(DAILY_VARIABLES),

        "timezone": "auto",

        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",

        "models": WEATHER_MODEL
    }

    for attempt in range(1, 4):

        try:

            response = requests.get(
                API_URL,
                params=params,
                timeout=120
            )

            response.raise_for_status()

            data = response.json()

            if data.get("error"):
                raise ValueError(
                    data.get("reason", "Unknown API error")
                )

            if "daily" not in data:
                raise ValueError(
                    "Daily weather data not found."
                )

            for variable in DAILY_VARIABLES:

                if variable not in data["daily"]:
                    raise ValueError(
                        f"Missing API variable: {variable}"
                    )

            return data

        except requests.exceptions.RequestException as error:

            print(
                f"[WARNING] Attempt {attempt}/3 failed "
                f"for {city['city']}: {error}"
            )

            if attempt < 3:
                time.sleep(2 ** attempt)

        except ValueError:
            raise

    raise RuntimeError(
        f"Failed to fetch data for {city['city']} after 3 attempts."
    )


# ==========================================
# 5. SAVE RAW JSON
# ==========================================

def save_raw_json(data, city):

    city_name = city["city"].lower().replace(" ", "_")

    output_path = RAW_DIR / f"{city_name}_raw_response.json"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"[SAVED JSON] {output_path.name}")


# ==========================================
# 6. CONVERT JSON TO DATAFRAME
# ==========================================

def convert_to_dataframe(data, city):

    daily_data = data["daily"]

    df = pd.DataFrame(daily_data)

    df = df.rename(
        columns={"time": "date"}
    )

    # Requested coordinates
    df.insert(
        0,
        "city",
        city["city"]
    )

    df.insert(
        1,
        "country",
        city["country"]
    )

    df.insert(
        2,
        "requested_latitude",
        city["latitude"]
    )

    df.insert(
        3,
        "requested_longitude",
        city["longitude"]
    )

    # Actual coordinates returned by API
    df.insert(
        4,
        "latitude",
        data.get("latitude")
    )

    df.insert(
        5,
        "longitude",
        data.get("longitude")
    )

    # Additional metadata
    df.insert(
        6,
        "timezone",
        data.get("timezone")
    )

    df.insert(
        7,
        "elevation",
        data.get("elevation")
    )

    df.insert(
        8,
        "weather_model",
        WEATHER_MODEL.upper()
    )

    df["date"] = pd.to_datetime(df["date"])

    return df


# ==========================================
# 7. SAVE CITY CSV
# ==========================================

def save_city_csv(df, city):

    city_name = city["city"].lower().replace(" ", "_")

    output_path = RAW_DIR / f"{city_name}_weather_raw.csv"

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"[SAVED CSV] {output_path.name}")


# ==========================================
# 8. MAIN COLLECTION PROCESS
# ==========================================

def collect_all_cities():

    all_data = []

    summaries = []

    errors = []

    total_cities = len(CITIES)

    print("=" * 60)
    print("OPEN-METEO WEATHER DATA COLLECTION")
    print("=" * 60)

    print("Date range:", START_DATE, "to", END_DATE)
    print("Weather model:", WEATHER_MODEL.upper())
    print("Number of cities:", total_cities)

    for index, city in enumerate(CITIES, start=1):

        print("\n" + "=" * 60)

        print(
            f"[{index}/{total_cities}] "
            f"Collecting {city['city']}, {city['country']}"
        )

        try:

            # Fetch API data
            data = fetch_weather_data(city)

            # Save original JSON
            save_raw_json(data, city)

            # Convert to DataFrame
            df = convert_to_dataframe(data, city)

            # Save individual CSV
            save_city_csv(df, city)

            # Add to combined dataset
            all_data.append(df)

            # Collect summary
            summaries.append({
                "city": city["city"],
                "country": city["country"],
                "rows": len(df),
                "start_date": df["date"].min(),
                "end_date": df["date"].max(),
                "missing_values": int(df.isnull().sum().sum()),
                "requested_latitude": city["latitude"],
                "requested_longitude": city["longitude"],
                "actual_latitude": data.get("latitude"),
                "actual_longitude": data.get("longitude"),
                "timezone": data.get("timezone")
            })

            print(
                f"[SUCCESS] {city['city']}: "
                f"{len(df)} rows collected."
            )

        except Exception as error:

            print(
                f"[ERROR] {city['city']}: {error}"
            )

            errors.append({
                "city": city["city"],
                "country": city["country"],
                "error": str(error)
            })

        time.sleep(REQUEST_DELAY)

    return all_data, summaries, errors


# ==========================================
# 9. SAVE COMBINED DATASET
# ==========================================

def save_combined_dataset(all_data):

    if not all_data:

        print("\n[ERROR] No city data was collected.")

        return None

    combined_df = pd.concat(
        all_data,
        ignore_index=True
    )

    combined_df = combined_df.sort_values(
        by=["city", "date"]
    ).reset_index(drop=True)

    output_path = RAW_DIR / "weather_raw.csv"

    combined_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n[SAVED COMBINED DATASET]", output_path)

    return combined_df


# ==========================================
# 10. SAVE COLLECTION REPORT
# ==========================================

def save_collection_report(summaries, errors):

    summary_path = RAW_DIR / "collection_summary.csv"

    error_path = RAW_DIR / "collection_errors.csv"

    pd.DataFrame(summaries).to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        errors,
        columns=["city", "country", "error"]
    ).to_csv(
        error_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n[SAVED SUMMARY]", summary_path)
    print("[SAVED ERRORS]", error_path)


# ==========================================
# 11. DISPLAY FINAL RESULTS
# ==========================================

def display_final_results(combined_df, summaries, errors):

    print("\n" + "=" * 60)
    print("FINAL COLLECTION REPORT")
    print("=" * 60)

    print("Successful cities:", len(summaries))
    print("Failed cities:", len(errors))

    if combined_df is not None:

        expected_days = len(
            pd.date_range(START_DATE, END_DATE, freq="D")
        )

        expected_rows = expected_days * total_city_count()

        print("Expected rows:", expected_rows)
        print("Actual rows:", len(combined_df))

        print("\nRows by city:")

        print(
            combined_df.groupby("city").size()
        )

        print("\nMissing values:")

        print(
            combined_df.isnull().sum()
        )

        print("\nDataset shape:", combined_df.shape)

    if errors:

        print("\nCities with errors:")

        for error in errors:
            print("-", error["city"], ":", error["error"])

    else:

        print("\nAll cities collected successfully!")


def total_city_count():

    return len(CITIES)


# ==========================================
# 12. MAIN
# ==========================================

def main():

    all_data, summaries, errors = collect_all_cities()

    combined_df = save_combined_dataset(all_data)

    save_collection_report(summaries, errors)

    display_final_results(
        combined_df,
        summaries,
        errors
    )

    if len(errors) == 0:

        print("\n[COMPLETED] All weather data collected.")

    else:

        print("\n[PARTIAL] Some cities could not be collected.")


if __name__ == "__main__":

    main()