
from pathlib import Path
import subprocess
import sys

# =====================================
# KONFIGURASI
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

PYTHON = sys.executable

SCRIPTS = {
    "inception": SRC_DIR / "ekstraksi_inception.py",
    "vit": SRC_DIR / "ekstraksi_vit.py",
    "training": SRC_DIR / "latih_classifier.py",
    "evaluation": SRC_DIR / "evaluasi_test.py",
    "prediction": SRC_DIR / "prediksi_gambar.py",
}

REQUIRED_OUTPUTS = [
    BASE_DIR / "outputs/features/inception_train.pt",
    BASE_DIR / "outputs/features/inception_val.pt",
    BASE_DIR / "outputs/features/inception_test.pt",
    BASE_DIR / "outputs/features/vit_train.pt",
    BASE_DIR / "outputs/features/vit_val.pt",
    BASE_DIR / "outputs/features/vit_test.pt",
    BASE_DIR / "outputs/models/inception_classifier.pth",
    BASE_DIR / "outputs/models/vit_classifier.pth",
    BASE_DIR / "outputs/metrics/perbandingan_test.csv",
]


# =====================================
# MENJALANKAN SCRIPT
# =====================================

def run_script(script, extra_args=None):

    command = [PYTHON, str(script)]

    if extra_args:
        command.extend(extra_args)

    print("\n" + "=" * 60)
    print("MENJALANKAN:", script.name)
    print("=" * 60)

    subprocess.run(
        command,
        cwd=BASE_DIR,
        check=True
    )


# =====================================
# CEK HASIL PROYEK
# =====================================

def check_status():

    print("\nSTATUS FILE PROYEK")
    print("-" * 60)

    all_ready = True

    for path in REQUIRED_OUTPUTS:

        exists = path.exists()

        status = "TERSEDIA" if exists else "BELUM ADA"

        print(f"[{status}] {path.relative_to(BASE_DIR)}")

        if not exists:
            all_ready = False

    print("-" * 60)

    if all_ready:
        print("Semua file utama proyek sudah tersedia.")
    else:
        print("Beberapa file belum tersedia.")

    return all_ready


# =====================================
# PREDIKSI GAMBAR BARU
# =====================================

def predict_image():

    image_path = input(
        "\nMasukkan lokasi gambar yang ingin diprediksi: "
    ).strip().strip('"')

    path = Path(image_path)

    if not path.is_absolute():
        path = BASE_DIR / path

    if not path.is_file():
        print("\nGambar tidak ditemukan.")
        return

    run_script(
        SCRIPTS["prediction"],
        [str(path)]
    )


# =====================================
# EVALUASI ULANG
# =====================================

def evaluate_again():

    required = [
        BASE_DIR / "outputs/features/inception_test.pt",
        BASE_DIR / "outputs/features/vit_test.pt",
        BASE_DIR / "outputs/models/inception_classifier.pth",
        BASE_DIR / "outputs/models/vit_classifier.pth",
    ]

    if not all(path.exists() for path in required):
        print("\nFile fitur test atau model belum lengkap.")
        print("Jalankan pipeline lengkap terlebih dahulu.")
        return

    run_script(SCRIPTS["evaluation"])


# =====================================
# PIPELINE LENGKAP
# =====================================

def full_pipeline():

    print("\nPERINGATAN:")
    print("Pipeline ini akan menjalankan ulang:")
    print("1. Ekstraksi fitur InceptionV3")
    print("2. Ekstraksi fitur Vision Transformer")
    print("3. Training kedua classifier")
    print("4. Evaluasi kedua model")
    print("\nProses ini membutuhkan waktu.")

    confirmation = input(
        "\nKetik YA untuk melanjutkan: "
    ).strip().upper()

    if confirmation != "YA":
        print("\nPipeline dibatalkan.")
        return

    run_script(SCRIPTS["inception"])
    run_script(SCRIPTS["vit"])
    run_script(SCRIPTS["training"])
    run_script(SCRIPTS["evaluation"])

    print("\nPIPELINE LENGKAP SELESAI.")


# =====================================
# MENU UTAMA
# =====================================

def main():

    while True:

        print("\n")
        print("=" * 60)
        print("KLASIFIKASI ALFABET BAHASA ISYARAT INDONESIA")
        print("PERBANDINGAN INCEPTIONV3 DAN VISION TRANSFORMER")
        print("=" * 60)

        print("1. Cek status file proyek")
        print("2. Prediksi gambar SIBI")
        print("3. Evaluasi ulang kedua model")
        print("4. Jalankan pipeline lengkap")
        print("0. Keluar")

        choice = input("\nPilih menu: ").strip()

        try:

            if choice == "1":
                check_status()

            elif choice == "2":
                predict_image()

            elif choice == "3":
                evaluate_again()

            elif choice == "4":
                full_pipeline()

            elif choice == "0":
                print("\nProgram selesai.")
                break

            else:
                print("\nPilihan tidak valid.")

        except subprocess.CalledProcessError as error:
            print("\nProgram gagal dijalankan.")
            print("Periksa pesan error di atas.")
            print("Kode proses:", error.returncode)

        except Exception as error:
            print("\nTerjadi kesalahan:", error)


if __name__ == "__main__":
    main()
