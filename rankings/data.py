"""Load the table, repair one entry error and build two feature sets."""
from pathlib import Path

import numpy as np
import pandas as pd

PATH = Path(__file__).parent.parent / "data" / "nirf_management_2022.csv"
NOT_SCALED = ["median_salary_inr"]


def load(path: Path = PATH) -> tuple[pd.DataFrame, pd.Series]:
    table = pd.read_csv(path)
    return table.drop(columns="rank"), table["rank"]


def repair(x: pd.DataFrame) -> pd.DataFrame:
    """Library spending identical to the salary bill is a copy error; use the median of the others."""
    x = x.astype(float).copy()
    wrong = x["spend_library_inr"] == x["spend_salaries_inr"]
    x.loc[wrong, "spend_library_inr"] = np.nan
    return x.fillna(x.median())


def per_student(x: pd.DataFrame) -> pd.DataFrame:
    """Divide counts and amounts by the number of students, so size alone cannot explain the rank."""
    scaled = x.drop(columns=["total_students", *NOT_SCALED]).div(x["total_students"], axis=0)
    return scaled.add_suffix("_per_student").join(x[NOT_SCALED])
