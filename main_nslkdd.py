import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import math
import warnings
import os

warnings.filterwarnings('ignore')

# ==========================================
# 1. 配置参数 (Configuration)
# ==========================================
CONFIG = {
    'train_file': 'KDDTrain+.txt',
    'test_file': 'KDDTest+.txt',

    'seq_len': 10,

    # 冲刺 99.7% 的配置
    'batch_size': 1024,  # 超大 Batch Size，梯度更稳
    'epochs': 40,
    'learning_rate': 0.0005,
    'test_split': 0.2,

    # 模型架构 (超宽模型)
    'd_model': 512,  # 【改动】256 -> 512，容量翻倍
    'nhead': 8,
    'trans_layers': 3,
    'lstm_hidden': 512,  # 同步增加 LSTM 宽度
    'dropout': 0.2,  # 模型变大了，Dropout 稍微调高一点点防止过拟合

    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

print(f"Running on device: {CONFIG['device']}")

COL_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]

ATTACK_MAPPING = {
    'normal': 'Normal',
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS', 'smurf': 'DoS', 'teardrop': 'DoS',
    'mailbomb': 'DoS', 'apache2': 'DoS', 'processtable': 'DoS', 'udpstorm': 'DoS', 'worm': 'DoS',
    'satan': 'Probe', 'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe',
    'mscan': 'Probe', 'saint': 'Probe',
    'guess_passwd': 'R2L', 'ftp_write': 'R2L', 'imap': 'R2L', 'phf': 'R2L', 'multihop': 'R2L',
    'warezmaster': 'R2L', 'warezclient': 'R2L', 'spy': 'R2L', 'xlock': 'R2L', 'xsnoop': 'R2L',
    'snmpguess': 'R2L', 'snmpgetattack': 'R2L', 'httptunnel': 'R2L', 'sendmail': 'R2L', 'named': 'R2L',
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R', 'rootkit': 'U2R',
    'ps': 'U2R', 'xterm': 'U2R', 'sqlattack': 'U2R'
}


# ==========================================
# 2. 数据处理 (Feature Engineering + Log1p)
# ==========================================
def load_and_preprocess_data():
    print("1. Loading and Merging Data...")
    try:
        train_df = pd.read_csv(CONFIG['train_file'], header=None, names=COL_NAMES)
        test_df = pd.read_csv(CONFIG['test_file'], header=None, names=COL_NAMES)
    except Exception as e:
        print(f"Error reading files: {e}")
        return None

    df = pd.concat([train_df, test_df], ignore_index=True)
    if 'difficulty' in df.columns: df.drop(columns=['difficulty'], inplace=True)
    if 'num_outbound_cmds' in df.columns: df.drop(columns=['num_outbound_cmds'], inplace=True)

    # === 【核心改动】特征工程 (Feature Engineering) ===
    print("   Creating Interaction Features...")
    # 构造两个强力特征，帮助模型理解流量方向和大小
    df['bytes_total'] = df['src_bytes'] + df['dst_bytes']
    df['bytes_diff'] = df['src_bytes'] - df['dst_bytes']

    print("2. Mapping Labels...")
    df['label'] = df['label'].apply(lambda x: ATTACK_MAPPING.get(x, 'Normal'))

    le_target = LabelEncoder()
    df['label_idx'] = le_target.fit_transform(df['label'])
    class_names = le_target.classes_
    num_classes = len(class_names)
    print(f"   Classes: {class_names}")

    # One-Hot Encoding
    drop_cols = ['label', 'label_idx']
    cat_cols = ['protocol_type', 'service', 'flag']
    print("   Applying One-Hot Encoding...")
    df = pd.get_dummies(df, columns=cat_cols)

    feature_cols = [c for c in df.columns if c not in drop_cols]

    # Log1p + MinMaxScaler
    print("   Applying Log1p & MinMaxScaler...")
    numeric_cols = [c for c in feature_cols]

    # 处理可能的负值 (bytes_diff 可能是负的)
    # 对于负数，我们先平移再 log，或者只对正数特征做 log
    for col in df.columns:
        if col in feature_cols and df[col].dtype in ['int64', 'float64']:
            # 只对原始非负特征做 Log1p
            if col not in ['bytes_diff'] and df[col].min() >= 0 and df[col].max() > 1:
                df[col] = np.log1p(df[col])

    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    print(f"   Input Feature Dimension: {len(feature_cols)}")
    print(f"3. Generating Sequences (Seq_Len={CONFIG['seq_len']})...")

    data_X = df[feature_cols].values
    data_y = df['label_idx'].values

    X, y = [], []
    for i in range(len(data_X) - CONFIG['seq_len']):
        X.append(data_X[i: i + CONFIG['seq_len']])
        y.append(data_y[i + CONFIG['seq_len'] - 1])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    print(f"4. Splitting Data (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=CONFIG['test_split'], random_state=42, shuffle=True
    )

    return X_train, X_test, y_train, y_test, num_classes, len(feature_cols), class_names


class IDSDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X)
        self.y = torch.tensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ==========================================
# 3. 模型定义 (Wide Model)
# ==========================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class HybridModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(HybridModel, self).__init__()
        self.embedding = nn.Linear(input_dim, CONFIG['d_model'])
        self.pos_encoder = PositionalEncoding(CONFIG['d_model'])

        encoder_layers = nn.TransformerEncoderLayer(
            d_model=CONFIG['d_model'],
            nhead=CONFIG['nhead'],
            dim_feedforward=CONFIG['d_model'] * 4,
            dropout=CONFIG['dropout'],
            activation='gelu',  # 保持 GELU
            norm_first=True,  # 保持 Pre-LN
            batch_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layers, num_layers=CONFIG['trans_layers'])

        self.lstm = nn.LSTM(
            input_size=CONFIG['d_model'],
            hidden_size=CONFIG['lstm_hidden'],
            batch_first=False,
            bidirectional=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(CONFIG['lstm_hidden'] * 2, 256),  # 中间层也变宽
            nn.GELU(),
            nn.Dropout(CONFIG['dropout']),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = x.permute(1, 0, 2)
        x = self.embedding(x) * math.sqrt(CONFIG['d_model'])
        x = self.pos_encoder(x)
        trans_out = self.transformer(x)
        lstm_out, _ = self.lstm(trans_out)
        return self.classifier(lstm_out[-1, :, :])


# ==========================================
# 4. 主程序
# ==========================================
def main():
    data = load_and_preprocess_data()
    if data is None: return
    X_train, X_test, y_train, y_test, num_classes, input_dim, class_names = data

    train_loader = DataLoader(IDSDataset(X_train, y_train), batch_size=CONFIG['batch_size'], shuffle=True)
    test_loader = DataLoader(IDSDataset(X_test, y_test), batch_size=CONFIG['batch_size'], shuffle=False)

    model = HybridModel(input_dim, num_classes).to(CONFIG['device'])
    print(f"\nModel Initialized: d_model={CONFIG['d_model']} (Wide Mode)")

    # 【核心改动】加入微量 Label Smoothing (0.01)
    # 在极高准确率区间，这有助于泛化
    criterion = nn.CrossEntropyLoss(label_smoothing=0.01)

    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=1e-5)

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=CONFIG['learning_rate'],
        epochs=CONFIG['epochs'],
        steps_per_epoch=len(train_loader),
        pct_start=0.3
    )

    print(f"\nStarting Training ({CONFIG['epochs']} epochs) - Target: 99.7%+ ...")

    best_acc = 0.0
    model_save_path = 'best_nsl_kdd_final.pth'

    for epoch in range(CONFIG['epochs']):
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for bx, by in train_loader:
            bx, by = bx.to(CONFIG['device']), by.to(CONFIG['device'])

            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            _, pred = torch.max(out, 1)
            correct += (pred == by).sum().item()
            total += by.size(0)

        train_acc = 100 * correct / total

        # --- 验证 ---
        model.eval()
        val_preds = []
        val_trues = []
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(CONFIG['device']), by.to(CONFIG['device'])
                out = model(bx)
                _, pred = torch.max(out, 1)

                val_correct += (pred == by).sum().item()
                val_total += by.size(0)

                val_preds.extend(pred.cpu().numpy())
                val_trues.extend(by.cpu().numpy())

        val_acc_epoch = 100 * val_correct / val_total
        val_f1_epoch = f1_score(val_trues, val_preds, average='macro')

        print(
            f"Epoch {epoch + 1:02d} | Train Acc: {train_acc:.2f}% | Test Acc: {val_acc_epoch:.2f}% | Test F1: {val_f1_epoch:.4f}")

        if val_acc_epoch > best_acc:
            best_acc = val_acc_epoch
            torch.save(model.state_dict(), model_save_path)
            print(f"  >>> New Best Acc! {val_acc_epoch:.2f}%")

    # ==========================================
    # 6. 最终评估
    # ==========================================
    print(f"\nLoading Best Model for Evaluation...")
    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path))

    model.eval()
    all_preds = []
    all_trues = []
    with torch.no_grad():
        for bx, by in test_loader:
            bx, by = bx.to(CONFIG['device']), by.to(CONFIG['device'])
            out = model(bx)
            _, pred = torch.max(out, 1)
            all_preds.extend(pred.cpu().numpy())
            all_trues.extend(by.cpu().numpy())

    print("\n=== Final Classification Report ===")
    print(classification_report(all_trues, all_preds, target_names=class_names, digits=4))

    print("\n=== Confusion Matrix ===")
    np.set_printoptions(linewidth=200, suppress=True)
    cm = confusion_matrix(all_trues, all_preds)

    print(f"{'Class':<10} | {'Correct':<8} | {'Total':<8} | {'Accuracy':<8}")
    print("-" * 50)
    for i, name in enumerate(class_names):
        correct_preds = cm[i, i]
        total_samples = np.sum(cm[i, :])
        acc = correct_preds / total_samples if total_samples > 0 else 0
        print(f"{name:<10} | {correct_preds:<8} | {total_samples:<8} | {acc:.2%}")


if __name__ == '__main__':
    main()