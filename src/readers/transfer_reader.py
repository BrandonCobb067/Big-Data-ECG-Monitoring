import zipfile
import re
from pathlib import Path
from src.readers.base_reader import BaseReader
from src.models.ecg_record import ECGRecord
from src.utils import extract_record_id, get_sorted_zip_entries


class TransferReader(BaseReader):
    def __init__(self, raw_zip_path: str, sample_rate: int = 250):
        # Sample rate is configurable; defaults to a standard 250Hz for wearables
        self.raw_zip_path = Path(raw_zip_path)
        self.sample_rate = sample_rate
        self.chunk_size = sample_rate * 10  # 10 second segments

    def yield_chunks(self):
        """
        Streams 10-second chunks from the IEEE Transfer Learning zip archive,
        ignoring noisy 'X' folders and macOS resource forks.
        """
        with zipfile.ZipFile(self.raw_zip_path, "r") as source:
            entries = get_sorted_zip_entries(source)

            for entry in entries:
                filename = entry.filename

                # Ignore directories, non-txt files, macOS metadata, and noisy 'X' subject folders
                if entry.is_dir() or not filename.endswith(".txt"):
                    continue
                if "__MACOSX/" in filename or Path(filename).name.startswith("._"):
                    continue
                if re.search(r"sub\d+X/", filename, re.IGNORECASE):
                    continue

                # Build a collision-free prefix from subject folder + base filename
                parts = Path(filename).parts
                parent = parts[1] if len(parts) > 2 else "root"
                base_name = extract_record_id(filename, ".txt")

                with source.open(entry) as input_file:
                    samples = []
                    chunk_idx = 0

                    for raw_line in input_file:
                        line = raw_line.decode("utf-8", errors="ignore").strip().rstrip("\\")
                        if not line:
                            continue

                        try:
                            # Format is either "ch,ecg,timestamp" or single-column float
                            cols = line.split(",")
                            value = float(cols[1]) if len(cols) >= 2 else float(cols[0])
                            samples.append([value])
                        except ValueError:
                            # Skip header/corrupt lines rather than injecting flat zeros
                            continue

                        if len(samples) == self.chunk_size:
                            yield ECGRecord(
                                record_id=f"{parent}_{base_name}_{chunk_idx:05d}",
                                sample_rate=self.sample_rate,
                                leads=["Single-Lead"],
                                units="mV",
                                samples=samples,
                            )
                            samples = []
                            chunk_idx += 1
