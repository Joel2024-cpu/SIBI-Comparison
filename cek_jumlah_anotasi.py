
from pathlib import Path

DATASET_DIR = Path(
    "dataset/sibi_alphabet_multi_bg_no_augmentation"
)

for split in ["train", "val", "test"]:
    label_dir = DATASET_DIR / "labels" / split

    print(f"\n===== {split.upper()} =====")

    total_files = 0
    total_lines = 0
    multiple_annotations = []

    for file in label_dir.glob("*.txt"):
        total_files += 1

        with open(file, "r") as f:
            lines = [
                line.strip()
                for line in f
                if line.strip()
            ]

        total_lines += len(lines)

        if len(lines) != 1:
            multiple_annotations.append(
                (file.name, len(lines))
            )

    print("Jumlah file label:", total_files)
    print("Jumlah baris anotasi:", total_lines)
    print("File dengan jumlah anotasi bukan 1:",
          len(multiple_annotations))

    for filename, count in multiple_annotations:
        print(f"{filename} -> {count} anotasi")

print("\nPemeriksaan selesai.")
