import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from src.readers.base_reader import BaseReader
from src.models.ecg_record import ECGRecord
from src.utils import extract_record_id, get_sorted_zip_entries


class ChapmanReader(BaseReader):
    LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

    def __init__(self, raw_zip_path: str):
        self.raw_zip_path = Path(raw_zip_path)
        self.label_map = self._load_diagnostics_labels()

    def _load_diagnostics_labels(self) -> dict:
        """
        Loads FileName -> Rhythm ground-truth labels from Diagnostics.xlsx (or .csv) located alongside ECGData.zip (or one directory up).
        """
        candidates = [
            self.raw_zip_path.parent / "Diagnostics.xlsx",
            self.raw_zip_path.parent / "Diagnostics.csv",
            self.raw_zip_path.parent.parent / "Diagnostics.xlsx",
            self.raw_zip_path.parent.parent / "Diagnostics.csv",
        ]
        diag_path = next((p for p in candidates if p.exists()), None)
        if diag_path is None:
            print("[ChapmanReader] WARNING: Diagnostics.xlsx not found; proceeding without labels.")
            return {}

        try:
            if diag_path.suffix.lower() == ".csv":
                df = pd.read_csv(diag_path)
            else:
                df = pd.read_excel(diag_path)

            col_map = {c.strip().lower(): c for c in df.columns}
            fname_col = col_map.get("filename")
            rhythm_col = col_map.get("rhythm")

            if not fname_col or not rhythm_col:
                print(
                    f"[ChapmanReader] WARNING: Expected 'FileName' and 'Rhythm' columns in {diag_path.name}."
                )
                return {}

            labels = {}
            for fname, rhythm in zip(df[fname_col], df[rhythm_col]):
                if pd.isna(fname) or pd.isna(rhythm):
                    continue
                key = str(fname).strip()
                if key.lower().endswith(".csv"):
                    key = key[:-4]
                labels[key] = str(rhythm).strip()

            print(f"[ChapmanReader] Loaded {len(labels)} rhythm labels from {diag_path.name}.")
            return labels
        except Exception as e:
            print(f"[ChapmanReader] WARNING: Failed to load labels from {diag_path.name}: {e}")
            return {}

    def yield_chunks(self):
        """
        Streams 10-second (5000 sample) chunks from the Chapman zip archive using C-accelerated pandas CSV parsing.
        """
        with zipfile.ZipFile(self.raw_zip_path, "r") as source:
            entries = get_sorted_zip_entries(source)

            for entry in entries:
                if entry.is_dir() or not entry.filename.endswith(".csv"):
                    continue

                record_id = extract_record_id(entry.filename, ".csv")

                with source.open(entry) as input_file:
                    df = pd.read_csv(input_file, encoding="utf-8-sig", dtype=np.float64)
                    if list(df.columns) != self.LEADS:
                        raise OSError(f"Unexpected lead header in {record_id}: {list(df.columns)}")

                    if len(df) == 5000:
                        arr = df.to_numpy(dtype=np.float64, copy=False)
                        if np.isnan(arr).any():
                            arr = np.nan_to_num(arr, nan=0.0)

                        yield ECGRecord(
                            record_id=record_id,
                            sample_rate=500,
                            leads=self.LEADS.copy(),
                            units="uV",
                            samples=arr.tolist(),
                            label=self.label_map.get(record_id),
                        )
