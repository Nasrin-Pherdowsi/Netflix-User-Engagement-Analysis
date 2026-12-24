"""Data preprocessing for the Netflix user engagement dataset.

The raw dataset is loaded as a NumPy structured array. Preprocessing:
  * coerces every column to the expected data type,
  * imputes missing numeric values with the column median and missing
    categorical values with the column mode,
  * drops rows with a missing target (churned),
  * removes duplicate user_id rows, keeping the first occurrence,
  * encodes churned as 0/1 (int8).
"""

import numpy as np

from src.config import DATASET_PATH
from src.ingestion.load_dataset import load_dataset

NUMERIC_COLUMNS = (
    "age",
    "account_age_months",
    "session_count",
    "avg_watch_time_minutes_per_week",
    "watch_sessions_per_week",
    "completion_rate",
    "avg_rating_given",
    "app_rating",
    "recommendation_click_rate",
    "days_since_last_login",
)

INTEGER_COLUMNS = (
    "age",
    "account_age_months",
    "session_count",
    "avg_watch_time_minutes_per_week",
    "watch_sessions_per_week",
    "completion_rate",
    "avg_rating_given",
    "app_rating",
    "recommendation_click_rate",
    "days_since_last_login",
)

CATEGORICAL_COLUMNS = (
    "gender",
    "region",
    "subscription_type",
    "payment_method",
    "primary_device",
    "favorite_genre",
    "time_of_day",
    "recommendation_source",
)

STRING_COLUMNS = ("user_id",) + CATEGORICAL_COLUMNS

MISSING_STRINGS = {"", "nan", "none", "null", "na", "n/a"}

CHURN_MAP = {
    0: 0,
    1: 1,
    "0": 0,
    "1": 1,
    "no": 0,
    "yes": 1,
    "false": 0,
    "true": 1,
}


def _is_missing_string(value):
    return str(value).strip().lower() in MISSING_STRINGS


def _as_float(value):
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return np.nan
    if _is_missing_string(value):
        return np.nan
    return float(value)


def encode_churn(values):
    """Encode churn values to int8 0/1. Invalid values raise ValueError."""
    encoded = np.empty(len(values), dtype=np.int8)
    for i, raw in enumerate(values):
        if isinstance(raw, (bool, np.bool_)):
            key = int(raw)
        elif isinstance(raw, (int, np.integer)):
            key = int(raw)
        elif isinstance(raw, (float, np.floating)):
            if np.isnan(raw):
                key = "nan"
            else:
                key = int(raw) if float(raw).is_integer() else str(raw)
        else:
            key = str(raw).strip().lower()

        if key not in CHURN_MAP:
            raise ValueError(f"Unsupported churn value: {raw!r}")
        encoded[i] = CHURN_MAP[key]
    return encoded


def preprocess_dataset(dataset=None):
    """Clean the dataset and return (clean_dataset, report).

    report is a dict describing what preprocessing changed.
    """
    if dataset is None:
        dataset = load_dataset()

    n_raw = len(dataset)
    report = {
        "raw_rows": n_raw,
        "missing_imputed": {},
        "dropped_missing_target": 0,
        "duplicate_user_ids_dropped": 0,
    }

    # Work on a dictionary of plain arrays first.
    columns = {}
    for name in STRING_COLUMNS:
        columns[name] = np.array([str(v).strip() for v in dataset[name]], dtype=object)

    for name in NUMERIC_COLUMNS:
        columns[name] = np.array([_as_float(v) for v in dataset[name]], dtype=np.float64)

    churn_values = list(dataset["churned"])

    # Drop rows with a missing target: imputing an outcome would invent labels.
    missing_target = np.array([_is_missing_string(v) for v in churn_values])
    report["dropped_missing_target"] = int(missing_target.sum())
    keep = ~missing_target
    for name in columns:
        columns[name] = columns[name][keep]
    churn_values = [v for v, k in zip(churn_values, keep) if k]

    # Impute missing numeric values with the median.
    for name in NUMERIC_COLUMNS:
        col = columns[name]
        missing = np.isnan(col)
        count = int(missing.sum())
        if count:
            median = float(np.nanmedian(col))
            col[missing] = median
            report["missing_imputed"][name] = count

    # Impute missing categorical values with the mode (most frequent value).
    for name in CATEGORICAL_COLUMNS:
        col = columns[name]
        missing = np.array([_is_missing_string(v) for v in col])
        count = int(missing.sum())
        if count:
            valid = col[~missing]
            values, counts = np.unique(valid, return_counts=True)
            mode = values[np.argmax(counts)]
            col[missing] = mode
            report["missing_imputed"][name] = count

    # Cast integer columns to int64 after imputation.
    for name in INTEGER_COLUMNS:
        columns[name] = np.rint(columns[name]).astype(np.int64)

    churn = encode_churn(churn_values)

    # Drop duplicate user_ids, keeping the first record.
    user_ids = columns["user_id"]
    _, first_index = np.unique(user_ids, return_index=True)
    first_index = np.sort(first_index)
    report["duplicate_user_ids_dropped"] = int(len(user_ids) - len(first_index))

    for name in columns:
        columns[name] = columns[name][first_index]
    churn = churn[first_index]

    # Build the cleaned structured array with explicit dtypes.
    dtype = (
        [("user_id", "U16")]
        + [(name, "U32") for name in CATEGORICAL_COLUMNS]
        + [(name, "i8") for name in INTEGER_COLUMNS]
        + [("churned", "i1")]
    )
    clean = np.empty(len(first_index), dtype=dtype)
    clean["user_id"] = columns["user_id"]
    for name in CATEGORICAL_COLUMNS:
        clean[name] = columns[name]
    for name in INTEGER_COLUMNS:
        clean[name] = columns[name]
    clean["churned"] = churn

    report["clean_rows"] = len(clean)
    return clean, report


def main():
    clean, report = preprocess_dataset()
    print("Preprocessing report")
    print("-" * 30)
    for key, value in report.items():
        print(f"{key}: {value}")
    return clean, report


if __name__ == "__main__":
    main()
