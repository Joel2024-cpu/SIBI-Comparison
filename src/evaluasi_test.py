
from pathlib import Path
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================
# KONFIGURASI
# =====================================

torch.set_num_threads(4)
DEVICE = torch.device("cpu")

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = BASE_DIR / "outputs" / "features"
MODEL_DIR = BASE_DIR / "outputs" / "models"

METRIC_DIR = BASE_DIR / "outputs" / "metrics"
PLOT_DIR = BASE_DIR / "outputs" / "plots"

METRIC_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# FUNGSI EVALUASI
# =====================================

def evaluate_model(model_name):

    print("\n" + "=" * 60)
    print(f"EVALUASI TEST: {model_name.upper()}")
    print("=" * 60)

    # Memuat fitur test
    test_path = FEATURE_DIR / f"{model_name}_test.pt"

    test_data = torch.load(
        test_path,
        map_location="cpu",
        weights_only=False
    )

    X_test = test_data["features"].float()
    y_test = test_data["labels"].long()
    test_classes = test_data["classes"]

    # Memuat checkpoint terbaik
    model_path = MODEL_DIR / f"{model_name}_classifier.pth"

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )

    classes = checkpoint["classes"]

    # Memastikan urutan kelas konsisten
    assert classes == test_classes, (
        "Urutan kelas model dan test tidak sama!"
    )

    # Membuat ulang classifier
    model = nn.Linear(
        checkpoint["input_dim"],
        checkpoint["num_classes"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # =================================
    # PREDIKSI TEST
    # =================================

    with torch.inference_mode():

        outputs = model(X_test.to(DEVICE))
        predictions = outputs.argmax(dim=1).cpu().numpy()

    y_true = y_test.numpy()

    # =================================
    # METRIK EVALUASI
    # =================================

    accuracy = accuracy_score(y_true, predictions)

    precision = precision_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )

    print("\nHASIL EVALUASI")
    print("-" * 40)
    print(f"Jumlah data test : {len(y_true)}")
    print(f"Accuracy         : {accuracy * 100:.2f}%")
    print(f"Precision Macro  : {precision * 100:.2f}%")
    print(f"Recall Macro     : {recall * 100:.2f}%")
    print(f"F1-Score Macro   : {f1 * 100:.2f}%")

    # =================================
    # CLASSIFICATION REPORT
    # =================================

    report = classification_report(
        y_true,
        predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")
    print(report)

    report_path = METRIC_DIR / f"{model_name}_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    # =================================
    # CONFUSION MATRIX
    # =================================

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=list(range(len(classes)))
    )

    plt.figure(figsize=(16, 14))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes
    )

    plt.title(f"Confusion Matrix - {model_name.upper()}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()

    cm_path = PLOT_DIR / f"{model_name}_confusion_matrix.png"

    plt.savefig(cm_path, dpi=300)
    plt.close()

    print("Confusion matrix disimpan:", cm_path)
    print("Classification report disimpan:", report_path)

    # =================================
    # SIMPAN PREDIKSI
    # =================================

    prediction_df = pd.DataFrame({
        "true_label": [classes[i] for i in y_true],
        "predicted_label": [
            classes[i] for i in predictions
        ]
    })

    prediction_path = METRIC_DIR / f"{model_name}_predictions.csv"
    prediction_df.to_csv(prediction_path, index=False)

    return {
        "model": model_name.upper(),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }


# =====================================
# EVALUASI KEDUA MODEL
# =====================================

if __name__ == "__main__":

    results = []

    for name in ["inception", "vit"]:
        result = evaluate_model(name)
        results.append(result)

    # =================================
    # PERBANDINGAN HASIL
    # =================================

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        METRIC_DIR / "perbandingan_test.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("PERBANDINGAN HASIL TEST")
    print("=" * 60)

    print(
        comparison.to_string(
            index=False,
            formatters={
                "accuracy": "{:.4f}".format,
                "precision": "{:.4f}".format,
                "recall": "{:.4f}".format,
                "f1_score": "{:.4f}".format
            }
        )
    )

    print("\nEvaluasi kedua model selesai.")
