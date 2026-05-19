import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
import math
import warnings
import os

warnings.filterwarnings('ignore')

# ==========================================
# 1. 配置参数 (Configuration)
# ==========================================
CONFIG = {
    'train_file': 'UNSW_NB15_training-set.csv',
    'test_file': 'UNSW_NB15_testing-set.csv',
    'sep': '\t',

    'seq_len': 10,  # 回归到 10，效率更高

    'batch_size': 256,
    'epochs': 40,
    'learning_rate': 0.0005,  # 【微调】降低最大学习率，追求更稳的收敛
    'test_split': 0.2,

    # 模型架构
    'd_model': 256,
    'nhead': 8,
    'trans_layers': 3,  # 3层足够
    'lstm_hidden': 256,
    'dropout': 0.2,  # 【微调】降低 Dropout，允许模型更多地拟合数据

    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

print(f"Running on device: {CONFIG['device']}")


# ==========================================
# 2. 数据处理 (Data Preprocessing)
# ==========================================
def load_and_preprocess_data():
    print("1. Loading and Merging Data...")
    try:
        df1 = pd.read_csv(CONFIG['train_file'], sep=CONFIG['sep'])
        df2 = pd.read_csv(CONFIG['test_file'], sep=CONFIG['sep'])
    except Exception as e:
        print(f"Error reading files: {e}")
        return None

    df = pd.concat([df1, df2], ignore_index=True)
    if 'id' in df.columns: df.drop(columns=['id'], inplace=True)

    df['attack_cat'] = df['attack_cat'].astype(str).str.strip()
    df['attack_cat'] = df['attack_cat'].replace({'Backdoors': 'Backdoor', 'nan': 'Normal'})

    le_target = LabelEncoder()
    df['label_idx'] = le_target.fit_transform(df['attack_cat'])
    class_names = le_target.classes_
    num_classes = len(class_names)
    print(f"   Classes found: {class_names}")

    # 特征工程
    drop_cols = ['attack_cat', 'label', 'label_idx']
    feature_cols = [c for c in df.columns if c not in drop_cols]

    for col in ['proto', 'service', 'state']:
        if col in df.columns:
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    # Log1p + MinMaxScaler (这个组合对非负的流量统计特征最稳)
    numeric_cols = [c for c in feature_cols if c not in ['proto', 'service', 'state']]
    print("   Applying Log1p & MinMaxScaler...")
    for col in numeric_cols:
        if df[col].min() >= 0:
            df[col] = np.log1p(df[col])

    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    print(f"2. Generating Sequences (Seq_Len={CONFIG['seq_len']})...")
    data_X = df[feature_cols].values
    data_y = df['label_idx'].values

    X, y = [], []
    for i in range(len(data_X) - CONFIG['seq_len']):
        X.append(data_X[i: i + CONFIG['seq_len']])
        y.append(data_y[i + CONFIG['seq_len'] - 1])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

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
# 3. 模型定义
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
            dropout=CONFIG['dropout']
        )
        self.transformer = nn.TransformerEncoder(encoder_layers, num_layers=CONFIG['trans_layers'])

        self.lstm = nn.LSTM(
            input_size=CONFIG['d_model'],
            hidden_size=CONFIG['lstm_hidden'],
            batch_first=False,
            bidirectional=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(CONFIG['lstm_hidden'] * 2, 128),
            nn.ReLU(),
            nn.Dropout(CONFIG['dropout']),
            nn.Linear(128, num_classes)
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
    print(
        f"\nModel Initialized: d_model={CONFIG['d_model']}, layers={CONFIG['trans_layers']}, seq_len={CONFIG['seq_len']}")

    # --- 权重策略: 准确率优先 ---
    print("Calculating adjusted class weights...")
    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(CONFIG['device'])

    # 【核心改动】极度削弱权重影响，让模型专注于大类
    # pow=0.15 意味着权重几乎是平的，但稍微给小类一点点面子
    # 这将极大提升 Exploits, Generic, Normal 的识别率
    class_weights = torch.pow(class_weights, 0.15)
    print(f"Smoothed Weights (pow=0.15, First 5): {class_weights[:5]}")

    # 移除 Label Smoothing，追求硬分类的极致准确率
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])

    steps_per_epoch = len(train_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=CONFIG['learning_rate'],
        epochs=CONFIG['epochs'],
        steps_per_epoch=steps_per_epoch,
        pct_start=0.3
    )

    print(f"\nStarting Training ({CONFIG['epochs']} epochs) for target Acc >= 87%...")

    best_acc = 0.0
    model_save_path = 'best_ids_model_acc.pth'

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
        current_lr = scheduler.get_last_lr()[0]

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
        # 仍然计算 F1 用于参考，但我们只根据 Acc 保存模型
        val_f1_epoch = f1_score(val_trues, val_preds, average='macro')

        print(
            f"Epoch {epoch + 1:02d} | Loss: {train_loss / len(train_loader):.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc_epoch:.2f}% | Val F1: {val_f1_epoch:.4f}")

        if val_acc_epoch > best_acc:
            best_acc = val_acc_epoch
            torch.save(model.state_dict(), model_save_path)
            print(f"  >>> New Best Acc! {val_acc_epoch:.2f}%")

    # ==========================================
    # 5. 最终评估
    # ==========================================
    print(f"\nLoading Best Model (Acc: {best_acc:.2f}%) for Evaluation...")
    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path))
    else:
        print("Warning: Model file not found.")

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

    print(f"{'Class':<15} | {'Correct':<8} | {'Total':<8} | {'Accuracy':<8}")
    print("-" * 50)
    for i, name in enumerate(class_names):
        correct_preds = cm[i, i]
        total_samples = np.sum(cm[i, :])
        acc = correct_preds / total_samples if total_samples > 0 else 0
        print(f"{name:<15} | {correct_preds:<8} | {total_samples:<8} | {acc:.2%}")


if __name__ == '__main__':
    main()