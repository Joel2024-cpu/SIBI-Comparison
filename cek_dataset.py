
from pathlib import Path
from collections import defaultdict
import re

# Lokasi dataset
DATASET_DIR = Path("dataset/sibi_alphabet_multi_bg_no_augmentation")

SPLITS = ["train", "val", "test"]

# Menyimpan hubungan ID kelas dan alfabet
class_to_letters = defaultdict(set)
letter_to_classes = defaultdict(set)

# Menghitung jumlah anotasi
class_counts = defaultdict(int)
letter_counts = defaultdict(int)

# Memeriksa pasangan gambar dan label
missing_images = []
missing_labels = []

print("=" * 60)
print("PEMERIKSAAN DATASET SIBI")
print("=" * 60)

for split in SPLITS:
    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    print(f"\n--- DATA {split.upper()} ---")

    if not image_dir.exists() or not label_dir.exists():
        print("Folder images atau labels tidak ditemukan!")
        continue

    label_files = list(label_dir.glob("*.txt"))

    print("Jumlah file label:", len(label_files))

    for label_file in label_files:
        # Mengambil alfabet dari nama file
        match = re.search(r"__([A-Z])_", label_file.stem)

        if not match:
            print("Nama file tidak dikenali:", label_file.name)
            continue

        letter = match.group(1)

        # Mencari gambar dengan nama yang sama
        image_path = image_dir / (label_file.stem + ".jpg")

        if not image_path.exists():
            missing_images.append(label_file.name)

        # Membaca anotasi
        with open(label_file, "r") as file:
            lines = file.readlines()

        for line in lines:
            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            class_to_letters[class_id].add(letter)
            letter_to_classes[letter].add(class_id)

            class_counts[class_id] += 1
            letter_counts[letter] += 1

# Menampilkan pemetaan kelas
print("\n" + "=" * 60)
print("PEMETAAN ID KELAS DAN ALFABET")
print("=" * 60)

for class_id in sorted(class_to_letters):
    letters = sorted(class_to_letters[class_id])
    print(f"ID {class_id:2} -> {', '.join(letters)}")

# Menampilkan jumlah gambar berdasarkan alfabet
print("\n" + "=" * 60)
print("JUMLAH ANOTASI PER ALFABET")
print("=" * 60)

for letter in sorted(letter_counts):
    print(f"Alfabet {letter}: {letter_counts[letter]}")

# Menampilkan masalah pemetaan
print("\n" + "=" * 60)
print("VALIDASI PEMETAAN")
print("=" * 60)

for letter, ids in sorted(letter_to_classes.items()):
    if len(ids) > 1:
        print(f"PERINGATAN: Alfabet {letter} memiliki ID berbeda: {ids}")

for class_id, letters in sorted(class_to_letters.items()):
    if len(letters) > 1:
        print(f"PERINGATAN: ID {class_id} digunakan oleh beberapa alfabet: {letters}")

print("\nJumlah kelas terdeteksi:", len(class_to_letters))
print("Jumlah alfabet terdeteksi:", len(letter_to_classes))
print("File label tanpa gambar JPG:", len(missing_images))

print("\nPemeriksaan selesai.")
