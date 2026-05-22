"""Read the raw Atlas Excel report and keep only the columns we use downstream."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

BID_COLUMNS: list[str] = ["BID_1", "BID_2", "BID_3", "BID_4"]
BID_SUCCESS_COLUMNS: list[str] = [
    "BID_1_SUCCESS",
    "BID_2_SUCCESS",
    "BID_3_SUCCESS",
    "BID_4_SUCCESS",
]
BID_FROM_COLUMNS: list[str] = [
    "BID_1_FROM",
    "BID_2_FROM",
    "BID_3_FROM",
    "BID_4_FROM",
]
KEEP_COLUMNS: list[str] = [
    "ROUTE",
    "MEV",
    "PROFIT",
    "WIN_BRIBE",
    "WIN_BID",
    *BID_COLUMNS,
    *BID_FROM_COLUMNS,
    *BID_SUCCESS_COLUMNS,
]


def load_raw_dataset(file_path: Path, sheet_name: str) -> pd.DataFrame:
    """Load the Excel report and apply the initial row filters from the notebook."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {file_path}. "
            "Set MEV_DATA_FILE_PATH or place the file at the expected location."
        )

    dataframe: pd.DataFrame = pd.read_excel(file_path, sheet_name=sheet_name)
    dataframe = dataframe[dataframe["MEV"] > 0]
    dataframe["TX_BLOCK"] = dataframe["TX_BLOCK"].astype(int)
    dataframe = dataframe.sort_values("TX_BLOCK")

    dataframe[BID_SUCCESS_COLUMNS] = (
        dataframe[BID_SUCCESS_COLUMNS].fillna(False).astype(bool)
    )
    has_any_success: pd.Series = dataframe[BID_SUCCESS_COLUMNS].any(axis=1)
    dataframe = dataframe[has_any_success]

    return dataframe[KEEP_COLUMNS].copy()
