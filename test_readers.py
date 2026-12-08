"""
Test to ensure the datasets are set up correctly
"""

from src.readers.peco_reader import PecoReader
from src.readers.chapman_reader import ChapmanReader
from src.readers.mitbih_reader import MitBihReader
from src.readers.ptbxl_reader import PTBXLReader
from src.readers.transfer_reader import TransferReader


def test_reader(name, reader_class, path):
    print(f"\n--- Testing {name} ---")
    try:
        reader = reader_class(path)
        chunks = 0
        for chunk in reader.yield_chunks():
            chunks += 1
            if chunks >= 5:  # Just verify it can successfully yield a few chunks
                break

        if chunks == 0:
            print(
                f"{name} completed without errors, but yielded 0 chunks. Check internal zip paths."
            )
        else:
            print(f"{name} successfully yielded chunks.")

    except Exception as e:
        print(f"{name} crashed: {e}")


if __name__ == "__main__":
    test_reader("Chapman", ChapmanReader, "data/chapman/raw/ECGData.zip")
    test_reader("MIT-BIH", MitBihReader, "data/mitbih/raw/mit-bih-dataset.zip")
    test_reader("PECO", PecoReader, "data/ieee_peco/raw/peco-dataset.zip")
    test_reader("PTB-XL", PTBXLReader, "data/ptbxl/raw/ptb-xl-dataset.zip")
    test_reader("Transfer", TransferReader, "data/ieee_transfer_learning/raw/DataFall.zip")
