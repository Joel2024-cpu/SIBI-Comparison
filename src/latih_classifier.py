
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import csv
import copy
import gc

# =====================================
# KONFIGURASI
# =====================================

torch.manual_seed(42)
torch.set_num_threads(4)

DEVICE = torch.device("cpu")

BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 5

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_DIR = BASE_DIR / "outputs" / "features"
MODEL_DIR = BASE_DIR / "outputs" / "models"
LOG_DIR = BASE_DIR / "outputs" / "logs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# FUNGSI MEMUAT FITUR
# =====================================

def load_features(model_name, split):

    path = FEATURE_DIR / f"{model_name}_{split}.pt"

    data = torch.load(path, map_location="cpu")

    features = data["features"].float()
    labels = data["labels"].long()

    return features, labels, data["classes"]


# =====================================
# FUNGSI TRAINING
# =====================================

def train_classifier(model_name):

    print("\n" + "=" * 60)
    print(f"TRAINING CLASSIFIER: {model_name.upper()}")
    print("=" * 60)

    X_train, y_train, classes = load_features(
        model_name, "train"
    )

    X_val, y_val, val_classes = load_features(
        model_name, "val"
    )

    assert classes == val_classes, "Urutan kelas tidak sama!"

    num_classes = len(classes)
    input_dim = X_train.shape[1]

    print("Jumlah fitur:", input_dim)
    print("Jumlah kelas:", num_classes)
    print("Data train:", len(X_train))
    print("Data validation:", len(X_val))

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Linear classifier
    model = nn.Linear(input_dim, num_classes).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    patience_counter = 0

    history = []

    # =================================
    # EPOCH TRAINING
    # =================================

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for features, labels in train_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(features)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        # =============================
        # VALIDATION
        # =============================

        model.eval()

        val_correct = 0
        val_total = 0
        val_loss_total = 0.0

        with torch.inference_mode():

            for features, labels in val_loader:

                features = features.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(features)
                loss = criterion(outputs, labels)

                predictions = outputs.argmax(dim=1)

                val_loss_total += loss.item() * labels.size(0)
                val_correct += (
                    predictions == labels
                ).sum().item()

                val_total += labels.size(0)

        val_loss = val_loss_total / val_total
        val_acc = val_correct / val_total

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc * 100:.2f}%"
        )

        # =============================
        # SIMPAN CHECKPOINT TERBAIK
        # =============================

        if val_acc > best_val_acc:

            best_val_acc = val_acc
            best_epoch = epoch + 1

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("\nEarly stopping aktif.")
            break

    # =================================
    # SIMPAN MODEL TERBAIK
    # =================================

    model.load_state_dict(best_state)

    model_path = MODEL_DIR / f"{model_name}_classifier.pth"

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "num_classes": num_classes,
        "classes": classes,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc
    }, model_path)

    # =================================
    # SIMPAN RIWAYAT TRAINING
    # =================================

    log_path = LOG_DIR / f"{model_name}_history.csv"

    with open(log_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    print("\nHASIL TERBAIK")
    print("Best epoch:", best_epoch)
    print(f"Best validation accuracy: {best_val_acc * 100:.2f}%")
    print("Model disimpan:", model_path)
    print("History disimpan:", log_path)

    del model, train_loader, val_loader
    del X_train, y_train, X_val, y_val
    gc.collect()

    return best_val_acc


# =====================================
# TRAINING KEDUA MODEL
# =====================================

if __name__ == "__main__":

    results = {}

    for name in ["inception", "vit"]:

        results[name] = train_classifier(name)

    print("\n" + "=" * 60)
    print("PERBANDINGAN VALIDATION ACCURACY")
    print("=" * 60)

    for name, accuracy in results.items():

        print(
            f"{name.upper():12s}: "
            f"{accuracy * 100:.2f}%"
        )

    print("\nTRAINING KEDUA CLASSIFIER SELESAI")
