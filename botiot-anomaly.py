import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, LabelEncoder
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
DATA_PATH = r"C:\Users\Asus\Downloads\botnet.csv"
BATCH_SIZE = 512
EPOCHS = 25
LR = 1e-3
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15  # test oranı otomatik 0.15

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)


# ============================================================
# 1) VERİ YÜKLEME & ÖN İŞLEME
# ============================================================
def load_and_preprocess(path):
    # Çoğu botnet CSV'si ";" ile ayrılmış
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip() for c in df.columns]
    print("Kolonlar (ham):", df.columns.tolist())

    # Boş / Unnamed kolonları temizle
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed") or c == ""]
    if unnamed:
        print("Silinen unnamed kolonlar:", unnamed)
        df = df.drop(columns=unnamed)

    # attack kolonu kontrolü
    if "attack" not in df.columns:
        raise ValueError(f"attack kolonu bulunamadı! Mevcut kolonlar: {df.columns.tolist()}")

    # pkSeqID'yi özelliklerden çıkar (ID niteliği)
    drop_cols = ["attack"]
    if "pkSeqID" in df.columns:
        drop_cols.append("pkSeqID")

    y_raw = df["attack"]
    X_df = df.drop(columns=drop_cols)

    # attack kolonunu 0/1'e çevir
    if np.issubdtype(y_raw.dtype, np.number):
        y = (y_raw.values.astype(float) > 0).astype(np.float32)
    else:
        y_str = y_raw.astype(str).str.lower().str.strip()
        # normal / benign / background -> 0, gerisi 1
        normal_tokens = {"0", "normal", "benign", "background", "nonattack", "noattack"}
        y = np.where(y_str.isin(normal_tokens), 0.0, 1.0).astype(np.float32)

    # Kategorik / sayısal ayır
    cat_cols, num_cols = [], []
    for c in X_df.columns:
        if X_df[c].dtype == "object":
            cat_cols.append(c)
        else:
            num_cols.append(c)

    print("Kategorik kolonlar:", cat_cols)
    print("Sayısal kolonlar   :", num_cols)

    # Kategorik kolonları label encode
    for c in cat_cols:
        le = LabelEncoder()
        X_df[c] = le.fit_transform(X_df[c].astype(str))

    # NaN / inf temizliği
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    X_df = X_df.fillna(X_df.mean(numeric_only=True))

    X = X_df.values.astype(np.float32)

    print(f"Özellik sayısı: {X.shape[1]}, Örnek sayısı: {X.shape[0]}")
    print("Genel sınıf dağılımı (0=Normal,1=Attack):", np.bincount(y.astype(int)))

    # Shuffle
    idx = np.arange(len(X))
    np.random.seed(RANDOM_SEED)
    np.random.shuffle(idx)
    X = X[idx]
    y = y[idx]

    return X, y, X_df.columns.tolist()


# ============================================================
# 2) TRAIN / VAL / TEST BÖLME
# ============================================================
def split_train_val_test(X, y, train_ratio=0.7, val_ratio=0.15):
    n = len(X)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    print(f"Train boyutu: {X_train.shape}")
    print(f"Val boyutu:   {X_val.shape}")
    print(f"Test boyutu:  {X_test.shape}")
    print("Train sınıf dağılımı:", np.bincount(y_train.astype(int)))
    print("Val   sınıf dağılımı:", np.bincount(y_val.astype(int)))
    print("Test  sınıf dağılımı:", np.bincount(y_test.astype(int)))

    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================
# 3) MODELLER
# ============================================================
class CNN1D(nn.Module):
    """1) Convolutional Neural Network (1D CNN)"""
    def __init__(self, n_features):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = x.unsqueeze(1)   # (B,1,F)
        x = self.conv(x)     # (B,64,F)
        x = self.pool(x)     # (B,64,1)
        x = x.squeeze(-1)    # (B,64)
        out = self.fc(x)     # (B,1)
        return out


class TemporalConvBlock(nn.Module):
    """AquaGraph–TConv için basit TCN bloğu (dilated conv + residual)."""
    def __init__(self, channels, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size,
                               padding=padding, dilation=dilation)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                               padding=padding, dilation=dilation)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.dropout(out)
        return self.relu(out + x)  # residual bağlantı


class AquaGraphTConv(nn.Module):
    """2) AquaGraph–TConv (özellikler üzerinde TCN tarzı konvolüsyon)."""
    def __init__(self, n_features):
        super().__init__()
        self.input_proj = nn.Conv1d(1, 32, kernel_size=1)
        self.block1 = TemporalConvBlock(32, kernel_size=3, dilation=1)
        self.block2 = TemporalConvBlock(32, kernel_size=3, dilation=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = x.unsqueeze(1)        # (B,1,F)
        x = self.input_proj(x)    # (B,32,F)
        x = self.block1(x)        # (B,32,F)
        x = self.block2(x)        # (B,32,F)
        x = self.pool(x)          # (B,32,1)
        x = x.squeeze(-1)         # (B,32)
        out = self.fc(x)          # (B,1)
        return out


class AECNN(nn.Module):
    """3) AE–CNN: CNN tabanlı encoder + decoder + sınıflandırma başı."""
    def __init__(self, n_features, latent_dim=32):
        super().__init__()
        # Encoder
        self.enc_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.enc_fc = nn.Linear(16 * n_features, latent_dim)

        # Decoder
        self.dec_fc = nn.Linear(latent_dim, 16 * n_features)
        self.dec_conv = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 1, kernel_size=3, padding=1)
        )

        # Sınıflandırma başı
        self.cls_head = nn.Linear(latent_dim, 1)

        self.n_features = n_features

    def forward(self, x):
        # x: (B,F)
        x_in = x.unsqueeze(1)                   # (B,1,F)
        h = self.enc_conv(x_in)                 # (B,16,F)
        h_flat = h.reshape(h.size(0), -1)       # (B,16*F)
        z = self.enc_fc(h_flat)                 # (B,latent)

        logits = self.cls_head(z)               # (B,1)

        # Rekonstrüksiyon
        dec = self.dec_fc(z)                    # (B,16*F)
        dec = dec.view(-1, 16, self.n_features) # (B,16,F)
        x_hat = self.dec_conv(dec)              # (B,1,F)
        x_hat = x_hat.squeeze(1)                # (B,F)

        return logits, x_hat


class CNNLSTM(nn.Module):
    """4) CNN–LSTM hibrit model."""
    def __init__(self, n_features, hidden_size=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = x.unsqueeze(1)            # (B,1,F)
        x = self.conv(x)              # (B,32,F)
        x = x.permute(0, 2, 1)        # (B,F,32) -> sequence
        out, _ = self.lstm(x)         # (B,F,H)
        h_last = out[:, -1, :]        # (B,H)
        logits = self.fc(h_last)      # (B,1)
        return logits


class GNNCNN(nn.Module):
    """5) GNN–CNN: basit bir learnable adjacency + 1D CNN."""
    def __init__(self, n_features):
        super().__init__()
        # Özellikler arası ilişkiyi modelleyen learnable adjacency
        self.A = nn.Parameter(torch.randn(n_features, n_features) * 0.01)

        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # Basit graph propagation: X_g = X @ A
        x_g = torch.matmul(x, self.A)          # (B,F)
        x_g = torch.relu(x_g)
        x_g = x_g.unsqueeze(1)                 # (B,1,F)
        x_g = self.conv(x_g)                   # (B,64,F)
        x_g = self.pool(x_g)                   # (B,64,1)
        x_g = x_g.squeeze(-1)                  # (B,64)
        logits = self.fc(x_g)                  # (B,1)
        return logits


# ============================================================
# 4) EĞİTİM & TAHMİN (pos_weight + threshold tuning)
# ============================================================
def train_one_model(
    name,
    model,
    train_loader,
    val_loader,
    pos_weight,
    epochs=25,
    lr=1e-3,
    ae_lambda=0.1,
    is_ae=False
):
    model.to(device)
    pos_weight_t = torch.tensor([pos_weight], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_t)
    mse = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device).unsqueeze(1)  # (B,) -> (B,1)

            optimizer.zero_grad()

            if is_ae:
                logits, x_hat = model(xb)
                cls_loss = bce(logits, yb)
                rec_loss = mse(x_hat, xb)
                loss = cls_loss + ae_lambda * rec_loss
            else:
                logits = model(xb)
                loss = bce(logits, yb)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)

        avg_loss = total_loss / len(train_loader.dataset)

        # validation loss
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device).unsqueeze(1)
                if is_ae:
                    logits, x_hat = model(xb)
                    cls_loss = bce(logits, yb)
                    rec_loss = mse(x_hat, xb)
                    loss = cls_loss + ae_lambda * rec_loss
                else:
                    logits = model(xb)
                    loss = bce(logits, yb)
                val_loss += loss.item() * xb.size(0)

        val_loss /= len(val_loader.dataset)
        print(f"[{name}] Epoch {epoch:03d}/{epochs} - Train Loss: {avg_loss:.4f} - Val Loss: {val_loss:.4f}")

    return model


def predict_scores(model, loader, is_ae=False):
    model.eval()
    all_scores = []
    all_labels = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            if is_ae:
                logits, _ = model(xb)
            else:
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
    best_f1 = 0.0
    for thr in thr_list:
        preds = (scores >= thr).astype(int)
        f1 = f1_score(y_true, preds, pos_label=1)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return best_thr, best_f1


def evaluate_model(name, model, val_loader, test_loader, is_ae=False):
    print(f"\n========== {name} SONUÇLARI ==========")

    # Validation için skorlar
    yv, sv = predict_scores(model, val_loader, is_ae=is_ae)
    best_thr, best_f1 = find_best_threshold(yv, sv)
    print(f"\n[{name}] Validation için en iyi eşik: {best_thr:.3f} (Attack F1 = {best_f1:.4f})")

    val_preds = (sv >= best_thr).astype(int)

    yt, st = predict_scores(model, test_loader, is_ae=is_ae)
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
        val_auc = roc_auc_score(yv, sv)
        val_aupr = average_precision_score(yv, sv)
        test_auc = roc_auc_score(yt, st)
        test_aupr = average_precision_score(yt, st)

        print(f"\n[VAL] ROC-AUC  : {val_auc:.4f}")
        print(f"[VAL] AUPRC    : {val_aupr:.4f}")
        print(f"[TEST] ROC-AUC : {test_auc:.4f}")
        print(f"[TEST] AUPRC   : {test_aupr:.4f}")
    except Exception as e:
        print("ROC/AUPRC hesaplanırken hata:", e)


# ============================================================
# 5) MAIN
# ============================================================
def main():
    # 1) Veri
    X, y, feature_cols = load_and_preprocess(DATA_PATH)

    # 2) Train/Val/Test
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        X, y, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO
    )

    # 3) Ölçekleme
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # 4) DataLoader'lar
    train_ds = TensorDataset(
        torch.tensor(X_train_s, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val_s, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )
    test_ds = TensorDataset(
        torch.tensor(X_test_s, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32),
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # 5) pos_weight (negatif/pozitif oranı)
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    pos_weight = n_neg / max(n_pos, 1)
    print(f"\nTrain'de pozitif sayısı: {n_pos}, negatif sayısı: {n_neg}, pos_weight: {pos_weight:.3f}")

    n_features = X_train_s.shape[1]
    print("n_features:", n_features)

    # 6) SADECE İSTEDİĞİN 5 MODEL
    model_defs = {
        "CNN1D":       ("cnn",   lambda: CNN1D(n_features)),
        "AquaGraphTConv": ("aqua",  lambda: AquaGraphTConv(n_features)),
        "AECNN":       ("aecnn", lambda: AECNN(n_features)),
        "CNNLSTM":     ("cnn_lstm", lambda: CNNLSTM(n_features)),
        "GNNCNN":      ("gnncnn", lambda: GNNCNN(n_features)),
    }

    for name, (kind, ctor) in model_defs.items():
        print("\n\n############################################")
        print(f"### {name} modeli eğitiliyor...")
        print("############################################\n")

        is_ae = (kind == "aecnn")
        model = ctor()
        model = train_one_model(
            name,
            model,
            train_loader,
            val_loader,
            pos_weight=pos_weight,
            epochs=EPOCHS,
            lr=LR,
            ae_lambda=0.1,
            is_ae=is_ae
        )
        evaluate_model(name, model, val_loader, test_loader, is_ae=is_ae)

    print("\nTÜM MODELLERİN EĞİTİMİ TAMAMLANDI.")


if __name__ == "__main__":
    main()
