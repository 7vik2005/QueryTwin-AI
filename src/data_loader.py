"""
data_loader.py

Dataset loading, validation, and cleaning for QueryTwin AI.

Responsibilities
----------------
- Load CSV from disk
- Schema validation (required columns)
- Null / empty / duplicate row removal
- Class-distribution profiling
- Optional sampling for fast dev iterations
"""

from typing import Optional

import pandas as pd

from src.config import TRAIN_DATA_PATH
from src.logger import get_logger

logger = get_logger(__name__)

# ============================================================
# REQUIRED SCHEMA
# ============================================================

REQUIRED_COLUMNS: list[str] = [
    "question1",
    "question2",
    "is_duplicate",
]


# ============================================================
# DATA LOADER
# ============================================================

class DataLoader:
    """
    End-to-end dataset loading and cleaning utility.

    Parameters
    ----------
    dataset_path : Path or str
        CSV file to load (defaults to ``TRAIN_DATA_PATH``).
    sample_frac : float or None
        If set, randomly sample this fraction of the data
        after cleaning (useful for quick experiments).
    """

    def __init__(
        self,
        dataset_path=TRAIN_DATA_PATH,
        sample_frac: Optional[float] = None,
    ):
        self.dataset_path = dataset_path
        self.sample_frac = sample_frac

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    def load_data(self) -> pd.DataFrame:
        """Read the raw CSV file."""
        logger.info("Loading dataset from %s", self.dataset_path)
        df = pd.read_csv(self.dataset_path)
        logger.info("Raw shape: %s", df.shape)
        return df

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    def validate_columns(self, df: pd.DataFrame) -> None:
        """Raise ``ValueError`` if required columns are missing."""
        missing = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        logger.info("Schema validation passed")

    # --------------------------------------------------------
    # DATASET SUMMARY
    # --------------------------------------------------------

    def dataset_summary(self, df: pd.DataFrame) -> dict:
        """Log and return a summary dict."""
        mem_mb = round(
            df.memory_usage(deep=True).sum() / 1024 ** 2, 2
        )
        dup_pct = round(
            df["is_duplicate"].mean() * 100, 2
        )

        summary = {
            "rows": len(df),
            "columns": len(df.columns),
            "memory_mb": mem_mb,
            "duplicate_pct": dup_pct,
            "non_duplicate_pct": round(100 - dup_pct, 2),
        }

        logger.info("=" * 55)
        logger.info("DATASET SUMMARY")
        logger.info("=" * 55)
        logger.info("Rows           : %s", f"{summary['rows']:,}")
        logger.info("Columns        : %s", summary["columns"])
        logger.info("Memory         : %s MB", summary["memory_mb"])
        logger.info("Duplicates     : %s%%", summary["duplicate_pct"])
        logger.info("Non-duplicates : %s%%", summary["non_duplicate_pct"])

        return summary

    # --------------------------------------------------------
    # CLEANING STEPS
    # --------------------------------------------------------

    def remove_nulls(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop rows where either question is NaN."""
        before = len(df)
        df = df.dropna(subset=["question1", "question2"])
        removed = before - len(df)
        if removed:
            logger.warning("Removed %s null rows", f"{removed:,}")
        return df

    def remove_empty_questions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop rows where either question is whitespace-only."""
        before = len(df)
        mask = (
            df["question1"].astype(str).str.strip().ne("")
            & df["question2"].astype(str).str.strip().ne("")
        )
        df = df[mask]
        removed = before - len(df)
        if removed:
            logger.warning("Removed %s empty-question rows", f"{removed:,}")
        return df

    def remove_duplicate_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop exact-duplicate rows."""
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        if removed:
            logger.warning("Removed %s duplicate rows", f"{removed:,}")
        return df

    # --------------------------------------------------------
    # CLEANING PIPELINE
    # --------------------------------------------------------

    def clean_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Execute the full cleaning chain."""
        logger.info("Starting dataset cleaning …")
        df = self.remove_nulls(df)
        df = self.remove_empty_questions(df)
        df = self.remove_duplicate_rows(df)
        logger.info("Clean dataset shape: %s", df.shape)
        return df

    # --------------------------------------------------------
    # MAIN ENTRY POINT
    # --------------------------------------------------------

    def load_and_clean(self) -> pd.DataFrame:
        """Load → validate → summarise → clean → (optional sample)."""
        df = self.load_data()
        self.validate_columns(df)
        self.dataset_summary(df)
        df = self.clean_dataset(df)

        if self.sample_frac is not None:
            df = df.sample(
                frac=self.sample_frac,
                random_state=42,
            ).reset_index(drop=True)
            logger.info(
                "Sampled %.0f%% → %s rows",
                self.sample_frac * 100,
                f"{len(df):,}",
            )

        return df


# ============================================================
# SELF-TEST
# ============================================================

if __name__ == "__main__":
    loader = DataLoader()
    df = loader.load_and_clean()
    logger.info("Final shape: %s", df.shape)
    logger.info("\n%s", df.head())
