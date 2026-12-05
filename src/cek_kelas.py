
from pathlib import Path
from collections import Counter

# Lokasi dataset
BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = (
    BASE_DIR
    / "dataset"
    / "sibi_alphabet_multi_bg_no_augmentation"
    / "images"
)

SPLITS = ["train", "val", "test"]

# 24 kelas alfabet SIBI (tanpa J dan Z)
EXPECTED_CLASSES = list("ABCDEFGHIKLMNOPQRSTUVWXY")

print("=" * 55)
print("PEMERIKSAAN KELAS DATASET SIBI")
print("=" * 55)

all_valid = True

for split in SPLITS:
    folder = IMAGE_DIR / split
    counts = Counter()
    invalid_files = []

    for image_path in folder.iterdir():
        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        filename = image_path.name

        if "__" not in filename:
            invalid_files.append(filename)
            continue

        label = filename.split("__", 1)[1][0].upper()

        if label not in EXPECTED_CLASSES:
            invalid_files.append(filename)
            continue

        counts[label] += 1

    print(f"\n{split.upper()}")
    print("-" * 35)

    for letter in EXPECTED_CLASSES:
        print(f"{letter}: {counts[letter]}")

    missing = [
        letter for letter in EXPECTED_CLASSES
        if counts[letter] == 0
    ]

    print(f"\nJumlah kelas: {len(counts)}")
    print(f"Jumlah gambar: {sum(counts.values())}")
    print(f"Kelas tidak ditemukan: {missing}")
    print(f"Nama file tidak valid: {len(invalid_files)}")

    if missing or invalid_files or len(counts) != 24:
        all_valid = False

print("\n" + "=" * 55)
print("STATUS:", "LULUS" if all_valid else "PERLU DIPERIKSA")
print("=" * 55)
