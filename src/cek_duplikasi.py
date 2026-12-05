
from pathlib import Path
from collections import defaultdict
import hashlib

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = (
    BASE_DIR
    / "dataset"
    / "sibi_alphabet_multi_bg_no_augmentation"
    / "images"
)

SPLITS = ["train", "val", "test"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Menyimpan hash dan lokasi gambar
hash_map = defaultdict(list)

print("Memeriksa duplikasi gambar...")
print("Mohon tunggu sampai selesai.\n")

for split in SPLITS:
    folder = IMAGE_DIR / split

    for path in folder.iterdir():
        if path.suffix.lower() not in EXTENSIONS:
            continue

        sha256 = hashlib.sha256()

        with open(path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(chunk)

        hash_map[sha256.hexdigest()].append(
            (split, path.name)
        )

# Ambil file yang muncul di lebih dari satu split
cross_split_duplicates = []

for file_hash, locations in hash_map.items():
    splits = {location[0] for location in locations}

    if len(splits) > 1:
        cross_split_duplicates.append(locations)

print("=" * 55)
print("HASIL PEMERIKSAAN DUPLIKASI")
print("=" * 55)

print(f"Total file diperiksa : {sum(map(len, hash_map.values()))}")
print(f"File unik berdasarkan SHA-256 : {len(hash_map)}")
print(f"Kelompok duplikasi antar-split : {len(cross_split_duplicates)}")

if cross_split_duplicates:
    print("\nContoh duplikasi:")
    for group in cross_split_duplicates[:20]:
        print("-")
        for split, filename in group:
            print(f"  {split}: {filename}")

    print("\nSTATUS: DITEMUKAN DUPLIKASI ANTAR-SPLIT")
else:
    print("\nSTATUS: TIDAK ADA DUPLIKASI IDENTIK ANTAR-SPLIT")
