import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    f1_score
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ============================================================
# 0) KONFİGÜRASYON
# ============================================================
DATA_PATH   = r"C:\Users\Asus\Downloads\batadal.csv"
BATCH_SIZE  = 256
EPOCHS      = 30
LR          = 1e-3
TRAIN_RATIO = 0.6
VAL_RATIO   = 0.2   # test otomatik 0.2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)


# ============================================================
# 1) VERİ YÜKLEME & ÖN İŞLEME
# ============================================================
def load_and_preprocess(path):
    df = pd.read_csv(path)
    print("İlk kolonlar:", df.columns.tolist())

    # DATETIME varsa sıraya koy
    if "DATETIME" in df.columns:
        df["DATETIME"] = pd.to_datetime(df["DATETIME"])
        df = df.sort_values("DATETIME")
    else:
        print("Uyarı: DATETIME kolonu yok, indeks sırasına göre devam ediliyor.")

    if "ATT_FLAG" not in df.columns:
        raise ValueError("ATT_FLAG kolonu bulunamadı! Veri setini kontrol et.")

    # Sayısal olmayan kolonları (DATETIME, ATT_FLAG hariç) sayısala çevir
    non_numeric_cols = [
        c for c in df.columns
        if c not in ["DATETIME", "ATT_FLAG"] and not np.issubdtype(df[c].dtype, np.number)
    ]
    if non_numeric_cols:
        print("Sayısala çevrilen kolonlar:", non_numeric_cols)
        for c in non_numeric_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # NaN'leri ortalamayla doldur (sadece numerik)
    df = df.fillna(df.mean(numeric_only=True))

    # Özellik kolonları
    feature_cols = [c for c in df.columns if c not in ["DATETIME", "ATT_FLAG"]]
    X = df[feature_cols].values.astype(np.float32)
    y = df["ATT_FLAG"].values.astype(np.float32)

    print(f"Özellik sayısı: {X.shape[1]}, Örnek sayısı: {X.shape[0]}")
    print("Sınıf dağılımı (0=Normal,1=Attack):", np.bincount(y.astype(int)))

    return X, y, feature_cols


def split_train_val_test(X, y, train_ratio=0.6, val_ratio=0.2):
    n = len(X)
    train_end = int(n * train_ratio)
    val_end   = int(n * (train_ratio + val_ratio))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
    X_test,  y_test  = X[val_end:], y[val_end:]

    print(f"Train boyutu: {X_train.shape}")
    print(f"Val   boyutu: {X_val.shape}")
    print(f"Test  boyutu: {X_test.shape}")
    print("Train sınıf dağılımı:", np.bincount(y_train.astype(int)))

    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================
# 2) MODEL TANIMLARI
# ============================================================

# 1️⃣ CNN1D
class CNN1D(nn.Module):
    """1D CNN – özellik vektörü üzerinde konvolüsyon"""
    def __init__(self, n_features):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc   = nn.Linear(64, 1)

    def forward(self, x):
        # x: (B, F)
        x = x.unsqueeze(1)          # (B,1,F)
        x = self.conv(x)            # (B,64,F)
        x = self.pool(x)            # (B,64,1)
        x = x.squeeze(-1)           # (B,64)
        out = self.fc(x)            # (B,1)
        return out


# 2️⃣ CNN + LSTM hibrit
class CNNLSTM(nn.Module):
    """CNN + LSTM hibrit model"""
    def __init__(self, n_features, hidden_size=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (B,F)
        x = x.unsqueeze(1)          # (B,1,F)
        x = self.conv(x)            # (B,64,F)
        x = x.permute(0, 2, 1)      # (B,F,64)
        out, _ = self.lstm(x)       # (B,F,H)
        h_last = out[:, -1, :]      # (B,H)
        out = self.fc(h_last)       # (B,1)
        return out


# 3️⃣ AECNN – Autoencoder + CNN tabanlı temsil
class AECNN(nn.Module):
    """AECNN – Encoder + Decoder yapısı, global pooling ile sabit boyut"""
    def __init__(self, n_features):
        super().__init__()
        # Encoder: kanal sayısını arttırıyoruz, uzunluk sabit kalabilir
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )
        # Decoder: rekonstrüksiyon için (şu an sadece yapı olarak duruyor)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(16, 1, kernel_size=3, padding=1)
        )
        # Uzunluktan bağımsız sabit özellik: global average pooling
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc   = nn.Linear(32, 1)

    def forward(self, x):
        # x: (B,F)
        x = x.unsqueeze(1)          # (B,1,F)
        z = self.encoder(x)         # (B,32,F)
        _ = self.decoder(z)         # (B,1,F) – istenirse rekonstrüksiyon loss eklenebilir
        z_pooled = self.pool(z)     # (B,32,1)
        z_pooled = z_pooled.squeeze(-1)  # (B,32)
        out = self.fc(z_pooled)     # (B,1)
        return out


# 4️⃣ AutoGraph – self-attention tabanlı model
class AutoGraph(nn.Module):
    """
    AutoGraph: Özellikler arası ilişkiyi multi-head self-attention ile öğrenen basit model.
    Burada heads=1 kullanıyoruz ki feature sayısı ne olursa olsun sorun çıkmasın.
    """
    def __init__(self, n_features, hidden=64, heads=1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=n_features,
            num_heads=heads,
            batch_first=True
        )
        self.fc1 = nn.Linear(n_features, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (B,F)
        # Her feature'ı aynı vektörden oluşan F uzunluklu bir sekans gibi düşünüyoruz
        x_seq = x.unsqueeze(1).repeat(1, x.shape[1], 1)  # (B,F,F)
        attn_out, _ = self.attn(x_seq, x_seq, x_seq)     # (B,F,F)
        x_mean = attn_out.mean(dim=1)                    # (B,F)
        h = torch.relu(self.fc1(x_mean))                 # (B,H)
        out = self.fc2(h)                                # (B,1)
        return out


# 5️⃣ CNNGNN – CNN + basit graph benzeri katman
class CNNGNN(nn.Module):
    """
    CNNGNN: CNN ile çıkarılan 64 boyutlu temsil üzerinde
    learnable adjacency (64x64) ile graph benzeri dönüşüm.
    """
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)

        # Conv sonrası kanal sayısına göre adjacency
        self.gnn_weight = nn.Parameter(torch.randn(64, 64))

        self.fc1 = nn.Linear(64, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (B,F)
        x = x.unsqueeze(1)                 # (B,1,F)
        x = torch.relu(self.conv1(x))      # (B,32,F)
        x = torch.relu(self.conv2(x))      # (B,64,F)
        x = x.mean(dim=2)                  # (B,64) – global pooling

        A = torch.softmax(self.gnn_weight, dim=-1)  # (64,64)
        x_gnn = torch.matmul(x, A)         # (B,64)

        h = torch.relu(self.fc1(x_gnn))    # (B,hidden)
        out = self.fc2(h)                  # (B,1)
        return out


# ============================================================
# 3) EĞİTİM & DEĞERLENDİRME
# ============================================================
def train_one_model(name, model, train_loader, val_loader, pos_weight, epochs=30, lr=1e-3):
    model.to(device)
    pos_weight_t = torch.tensor([pos_weight], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device).unsqueeze(1)   # (B,) -> (B,1)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)

        avg_loss = total_loss / len(train_loader.dataset)
        print(f"[{name}] Epoch {epoch:02d}/{epochs} - Train Loss: {avg_loss:.4f}")

    return model


def predict_scores(model, loader):
    model.eval()
    all_scores = []
    all_labels = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            all_scores.append(probs)
            all_labels.append(yb.numpy().ravel())
    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    return labels, scores


def find_best_threshold(y_true, scores):
    thr_list = np.linspace(0.05, 0.95, 19)
    best_thr = 0.5
    best_f1  = 0.0
    for thr in thr_list:
        preds = (scores >= thr).astype(int)
        f1 = f1_score(y_true, preds, pos_label=1)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return best_thr, best_f1


def evaluate_model(name, model, val_loader, test_loader):
    print(f"\n========== {name} SONUÇLARI ==========")

    # 1) VAL için en iyi eşik
    yv, sv = predict_scores(model, val_loader)
    best_thr, best_f1 = find_best_threshold(yv, sv)
    print(f"[{name}] Validation için en iyi eşik: {best_thr:.3f} (Attack F1 = {best_f1:.4f})")

    val_preds = (sv >= best_thr).astype(int)

    # 2) TEST set performansı
    yt, st = predict_scores(model, test_loader)
    test_preds = (st >= best_thr).astype(int)

    print("\n[VAL] Classification Report")
    print(classification_report(yv, val_preds, digits=4, zero_division=0))
    print("[VAL] Confusion Matrix")
    print(confusion_matrix(yv, val_preds))

    print("\n[TEST] Classification Report")
    print(classification_report(yt, test_preds, digits=4, zero_division=0))
    print("[TEST] Confusion Matrix")
    print(confusion_matrix(yt, test_preds))

    # ROC-AUC & AUPRC
    try:
        val_auc  = roc_auc_score(yv, sv)
        val_aupr = average_precision_score(yv, sv)
        test_auc = roc_auc_score(yt, st)
        test_aupr = average_precision_score(yt, st)

        print(f"\n[VAL]  ROC-AUC : {val_auc:.4f}")
        print(f"[VAL]  AUPRC   : {val_aupr:.4f}")
        print(f"[TEST] ROC-AUC : {test_auc:.4f}")
        print(f"[TEST] AUPRC   : {test_aupr:.4f}")
    except Exception as e:
        print("ROC/AUPRC hesaplanırken hata:", e)


# ============================================================
# 4) MAIN
# ============================================================
def main():
    # 1) Veri
    X, y, feature_cols = load_and_preprocess(DATA_PATH)

    # 2) Train / Val / Test
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        X, y, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO
    )

    # 3) Ölçekleme
    scaler   = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    # 4) DataLoader'lar
    train_ds = TensorDataset(
        torch.tensor(X_train_s, dtype=torch.float32),
        torch.tensor(y_train,   dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val_s, dtype=torch.float32),
        torch.tensor(y_val,   dtype=torch.float32),
    )
    test_ds = TensorDataset(
        torch.tensor(X_test_s, dtype=torch.float32),
        torch.tensor(y_test,   dtype=torch.float32),
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    # 5) pos_weight (dengesiz sınıflar için)
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    pos_weight = n_neg / max(n_pos, 1)
    print(f"\nTrain'de pozitif sayısı: {n_pos}, negatif sayısı: {n_neg}, pos_weight: {pos_weight:.3f}")

    n_features = X_train_s.shape[1]
    print("n_features:", n_features)

    # 6) Modeller
    model_defs = {
        "CNN1D":    lambda: CNN1D(n_features),
        "CNNLSTM":  lambda: CNNLSTM(n_features),
        "AECNN":    lambda: AECNN(n_features),
        "AutoGraph":lambda: AutoGraph(n_features),
        "CNNGNN":   lambda: CNNGNN(n_features),
    }

    for name, ctor in model_defs.items():
        print("\n\n############################################")
        print(f"### {name} modeli eğitiliyor...")
        print("############################################\n")

        model = ctor()
        model = train_one_model(
            name,
            model,
            train_loader,
            val_loader,
            pos_weight=pos_weight,
            epochs=EPOCHS,
            lr=LR
        )
        evaluate_model(name, model, val_loader, test_loader)

    print("\nTÜM MODELLERİN EĞİTİMİ TAMAMLANDI.")


if __name__ == "__main__":
    main()
