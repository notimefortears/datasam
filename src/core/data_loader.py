import pandas as pd
from pathlib import Path
from typing import Union


class DataLoader:
    @staticmethod
    def from_upload(uploaded_file) -> pd.DataFrame:
        suffix = Path(uploaded_file.name).suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(uploaded_file)
        elif suffix in {".xlsx", ".xls"}:
            return pd.read_excel(uploaded_file)
        elif suffix == ".json":
            return pd.read_json(uploaded_file)
        raise ValueError(f"Unsupported format: {suffix}. Use CSV, Excel, or JSON.")

    @staticmethod
    def from_path(path: Union[str, Path]) -> pd.DataFrame:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path)
        elif suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path)
        elif suffix == ".json":
            return pd.read_json(path)
        raise ValueError(f"Unsupported format: {suffix}")
