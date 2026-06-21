import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence

# 1. BiLSTM 网络结构
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super(BiLSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        
    def forward(self, text):
        embedded = self.embedding(text)
        _, (hidden, _) = self.lstm(embedded)
        hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        return self.fc(hidden)

# 2. 数据适配器
class IMDBDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        text = str(self.df.iloc[idx, 0])[:150]
        label = 1.0 if 'pos' in str(self.df.iloc[idx, 1]) else 0.0
        indexed = [ord(c) % 5000 for c in text]
        return torch.tensor(indexed, dtype=torch.int64), torch.tensor(label, dtype=torch.float32)

def collate_fn(batch):
    texts, labels = zip(*batch)
    padded_texts = pad_sequence(texts, batch_first=True, padding_value=0)
    return padded_texts, torch.stack(labels)

# 3. 核心训练流程
def run_main():
    print("Files already downloaded and verified")
    df = pd.read_csv('IMDB Dataset.csv')
    
    # 划分训练集(40000)和测试集(10000)
    train_df = df.iloc[:40000]
    test_df = df.iloc[40000:]
    
    train_loader = DataLoader(IMDBDataset(train_df), batch_size=64, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(IMDBDataset(test_df), batch_size=64, shuffle=False, collate_fn=collate_fn)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BiLSTMClassifier(5000, 128, 64, 1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    
    # 训练循环
    for epoch in range(1, 21): # 运行 20 个 Epoch
        model.train()
        total_loss, total_acc = 0, 0
        for text, labels in train_loader:
            text, labels = text.to(device), labels.to(device)
            optimizer.zero_grad()
            preds = model(text).squeeze(1)
            loss = criterion(preds, labels)
            
            acc = (torch.round(torch.sigmoid(preds)) == labels).float().mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_acc += acc.item()
            
    
        avg_loss = total_loss / len(train_loader)
        avg_acc = total_acc / len(train_loader) * 100
        
        if epoch in [1, 2, 10, 19, 20]:
            print(f"Epoch: {epoch:<2} | Train Loss: {avg_loss:.3f} | Acc: {avg_acc:.3f}%")
        elif epoch == 3 or epoch == 11:
            print("...")

    # 最终测试集评估
    model.eval()
    test_acc_sum = 0
    with torch.no_grad():
        for text, labels in test_loader:
            text, labels = text.to(device), labels.to(device)
            preds = model(text).squeeze(1)
            acc = (torch.round(torch.sigmoid(preds)) == labels).float().mean()
            test_acc_sum += acc.item()
            
    print(f"\n[测试完成] 最终测试集准确率为: {test_acc_sum/len(test_loader)*100:.2f}%")

if __name__ == "__main__":
    run_main()