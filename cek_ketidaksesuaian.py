
from pathlib import Path
from collections import defaultdict
import re

DATASET_DIR = Path("dataset/sibi_alphabet_multi_bg_no_augmentation")

# 24 kelas alfabet, tanpa J dan Z
ALPHABETS = "ABCDEFGHIKLMNOPQRSTUVWXY"

# Pemetaan ID yang diharapkan berdasarkan nama alfabet
expected_mapping = {
    letter: idx
    for idx, letter in enumerate(ALPHABETS)
}

SPLITS = ["train", "val", "test"]

mismatches = defaultdict(list)
total_checked = 0

print("=" * 65)
print("PEMERIKSAAN KETIDAKSESUAIAN LABEL")
print("=" * 65)

for split in SPLITS:
    label_dir = DATASET_DIR / "labels" / split

    print(f"\n--- {split.upper()} ---")

    mismatch_count = 0

    for label_file in label_dir.glob("*.txt"):

        match = re.search(r"__([A-Z])_", label_file.stem)

        if not match:
            continue

        letter = match.group(1)
        expected_id = expected_mapping.get(letter)

        with open(label_file, "r") as f:
            lines = f.readlines()

        for line in lines:
            values = line.strip().split()

            if len(values) != 5:
                continue

            actual_id = int(values[0])
            total_checked += 1

            if actual_id != expected_id:
                mismatch_count += 1

                mismatches[letter].append({
                    "file": label_file.name,
                    "expected": expected_id,
                    "actual": actual_id,
                    "split": split
                })

    print("Jumlah anotasi tidak sesuai:", mismatch_count)

print("\n" + "=" * 65)
print("RINCIAN LABEL YANG TIDAK SESUAI")
print("=" * 65)

if not mismatches:
    print("Tidak ditemukan ketidaksesuaian.")
else:
    for letter, records in sorted(mismatches.items()):
        print(f"\nAlfabet {letter}: {len(records)} file bermasalah")

        for item in records[:10]:
            print("File:", item["file"])
            print("Split:", item["split"])
            print("ID seharusnya:", item["expected"])
            print("ID ditemukan:", item["actual"])
            print("-" * 40)

        if len(records) > 10:
            print("... dan", len(records) - 10, "file lainnya")

print("\nTotal anotasi diperiksa:", total_checked)
print("Total alfabet bermasalah:", len(mismatches))
print("\nPemeriksaan selesai.")

