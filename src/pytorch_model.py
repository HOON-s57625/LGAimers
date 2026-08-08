import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class TabularDataset(Dataset):
    def __init__(self, X_cat, X_num, y=None):
        self.X_cat = torch.tensor(X_cat, dtype=torch.long)
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1) if y is not None else None

    def __len__(self):
        return len(self.X_cat)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.X_cat[idx], self.X_num[idx], self.y[idx]
        return self.X_cat[idx], self.X_num[idx]

class PyTorchTabularMLP(nn.Module):
    def __init__(self, cat_cardinalities, emb_dims, num_features):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=max(cardinality + 3, 4), embedding_dim=dim)
            for cardinality, dim in zip(cat_cardinalities, emb_dims)
        ])
        
        total_emb_dim = sum(emb_dims)
        self.batch_norm_num = nn.BatchNorm1d(num_features)
        
        in_dim = total_emb_dim + num_features
        
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.2),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x_cat, x_num):
        emb_outs = []
        for i, emb in enumerate(self.embeddings):
            # Clamp values to valid embedding range (treating -1 as index 0)
            cat_val = torch.clamp(x_cat[:, i] + 1, min=0, max=emb.num_embeddings - 1)
            emb_outs.append(emb(cat_val))
            
        x_emb = torch.cat(emb_outs, dim=1)
        x_num_norm = self.batch_norm_num(x_num)
        
        x_all = torch.cat([x_emb, x_num_norm], dim=1)
        return self.mlp(x_all)

class PyTorchRegressorWrapper:
    def __init__(self, cat_cols, num_cols, epochs=12, batch_size=2048, lr=1e-3, device=None):
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None

    def fit(self, df_x, y):
        X_cat = df_x[self.cat_cols].values.astype(np.int64)
        X_num = df_x[self.num_cols].values.astype(np.float32)
        
        cat_cardinalities = [int(df_x[c].max()) + 1 for c in self.cat_cols]
        emb_dims = [min(32, max(4, (card + 1) // 2)) for card in cat_cardinalities]
        num_features = len(self.num_cols)
        
        self.model = PyTorchTabularMLP(cat_cardinalities, emb_dims, num_features).to(self.device)
        
        dataset = TabularDataset(X_cat, X_num, y)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.MSELoss()
        
        self.model.train()
        print(f"[PyTorch MLP] Training on {self.device} for {self.epochs} epochs...")
        t0 = time.time()
        for epoch in range(self.epochs):
            total_loss = 0.0
            count = 0
            for x_cat_b, x_num_b, y_b in dataloader:
                x_cat_b = x_cat_b.to(self.device)
                x_num_b = x_num_b.to(self.device)
                y_b = y_b.to(self.device)
                
                optimizer.zero_grad()
                preds = self.model(x_cat_b, x_num_b)
                loss = criterion(preds, y_b)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item() * len(y_b)
                count += len(y_b)
            avg_loss = total_loss / count
            if (epoch + 1) % 4 == 0 or epoch == self.epochs - 1:
                print(f"  Epoch {epoch+1}/{self.epochs} | Loss (MSE): {avg_loss:.6f}")
        print(f"[PyTorch MLP] Completed in {time.time()-t0:.1f}s")
        return self

    def predict(self, df_x):
        X_cat = df_x[self.cat_cols].values.astype(np.int64)
        X_num = df_x[self.num_cols].values.astype(np.float32)
        
        dataset = TabularDataset(X_cat, X_num)
        dataloader = DataLoader(dataset, batch_size=self.batch_size * 2, shuffle=False)
        
        self.model.eval()
        preds_list = []
        with torch.no_grad():
            for x_cat_b, x_num_b in dataloader:
                x_cat_b = x_cat_b.to(self.device)
                x_num_b = x_num_b.to(self.device)
                preds = self.model(x_cat_b, x_num_b).cpu().numpy().flatten()
                preds_list.append(preds)
                
        return np.concatenate(preds_list)
