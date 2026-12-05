
from pathlib import Path
from collections import Counter
import re

DATASET_DIR = Path(
    "dataset/sibi_alphabet_multi_bg_no_augmentation"
)

SPLITS = ["train", "val", "test"]
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

all_letters = set("ABCDEFGHIKLMNOPQRSTUVWXY")

grand_total = 0
all_classes = set()

print("=" * 65)
print("AUDIT GAMBAR DATASET SIBI")
print("=" * 65)

for split in SPLITS:
    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    image_files = [
        f for f in image_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
    ]

    counts = Counter()
    invalid_names = []
    missing_labels = []

    for image_path in image_files:
        match = re.search(r"__([A-Z])_", image_path.stem)

        if not match:
            invalid_names.append(image_path.name)
            continue

        letter = match.group(1)
        counts[letter] += 1
        all_classes.add(letter)

        label_path = label_dir / (image_path.stem + ".txt")

        if not label_path.exists():
            missing_labels.append(image_path.name)

    print(f"\n===== {split.upper()} =====")
    print("Total gambar:", len(image_files))

    for letter in sorted(counts):
        print(f"{letter}: {counts[letter]}")

    print("Nama file tidak dikenali:", len(invalid_names))
    print("Gambar tanpa file label:", len(missing_labels))

    if invalid_names:
        print("Contoh nama tidak dikenali:", invalid_names[:5])

    if missing_labels:
        print("Contoh label tidak ditemukan:", missing_labels[:5])

    grand_total += len(image_files)

print("\n" + "=" * 65)
print("RINGKASAN DATASET")
print("=" * 65)

print("Total seluruh gambar:", grand_total)
print("Jumlah kelas:", len(all_classes))
print("Kelas ditemukan:", sorted(all_classes))
print("Kelas belum ditemukan:", sorted(all_letters - all_classes))

print("\nAudit selesai.")
