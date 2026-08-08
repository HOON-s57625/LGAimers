import os
import joblib
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import xgboost as xgb
import lightgbm as lgb
from feature_engineering_v5 import (
    engineer_features_v5, build_trackman_meta_dict, build_pitcher_cluster_dict, 
    extract_zscore_stats, get_target_encoding
)

ID_COL = "row_id"
TARGET_COL = "control_success"

class TabularTransformer(nn.Module):
    def __init__(self, cat_cardinalities, num_features, d_model=32, nhead=4, num_layers=2):
        super().__init__()
        self.cat_embeddings = nn.ModuleList([nn.Embedding(max(c+3, 4), d_model) for c in cat_cardinalities])
        
        self.num_weights = nn.Parameter(torch.randn(num_features, d_model) * 0.02)
        self.num_bias = nn.Parameter(torch.randn(num_features, d_model) * 0.02)
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, dropout=0.2, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
    def forward(self, x_cat, x_num):
        batch_size = x_cat.size(0)
        
        cat_embs = [emb(torch.clamp(x_cat[:, i]+1, 0, emb.num_embeddings-1)).unsqueeze(1) for i, emb in enumerate(self.cat_embeddings)]
        if len(cat_embs) > 0:
            cat_embs = torch.cat(cat_embs, dim=1)
        else:
            cat_embs = torch.empty(batch_size, 0, self.cls_token.size(-1), device=x_cat.device)
            
        num_embs = x_num.unsqueeze(-1) * self.num_weights.unsqueeze(0) + self.num_bias.unsqueeze(0)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        
        x = torch.cat([cls_tokens, cat_embs, num_embs], dim=1) 
        x = self.transformer(x)
        return self.head(x[:, 0, :])

class TabularWeightedDataset(Dataset):
    def __init__(self, X_cat, X_num, y, w):
        self.X_cat = torch.tensor(X_cat, dtype=torch.long)
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        self.w = torch.tensor(w, dtype=torch.float32).unsqueeze(1)
    def __len__(self): return len(self.X_cat)
    def __getitem__(self, idx): return self.X_cat[idx], self.X_num[idx], self.y[idx], self.w[idx]

def train_v5():
    print("=== V5: BEYOND GRANDMASTER (FT-Transformer & OOF Target Encoding) ===")
    
    BASE_DIR = "./baseline/open"
    TRAIN_PATH = os.path.join(BASE_DIR, "data", "train.csv")
    TRACKMAN_PATH = os.path.join(BASE_DIR, "data", "trackman_history.csv")
    
    meta_dict, _ = build_trackman_meta_dict(TRACKMAN_PATH)
    
    print("Loading train.csv...")
    df = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
    
    # 1. Z-Score Stats
    zscore_stats = extract_zscore_stats(df)
    
    # 2. Pitcher Arsenal Clustering
    pitcher_cluster_dict = build_pitcher_cluster_dict(df)
    
    # 3. Target Encoding (V5 New Feature)
    df, te_dicts = get_target_encoding(df, target_col=TARGET_COL, n_splits=5, smoothing=20)
    
    # 4. Engineer Features (V5)
    df = engineer_features_v5(df, meta_dict, pitcher_cluster_dict, zscore_stats, te_dicts)
    
    # 5. Time-Decay Sample Weighting
    weight_map = {2019: 0.2, 2020: 0.3, 2021: 0.4, 2022: 0.6, 2023: 0.8, 2024: 1.5}
    df["sample_weight"] = df["season"].map(weight_map).astype(np.float32)
    sample_weights = df["sample_weight"].values
    
    CAT_COLS = [
        "game_month", "game_dayofweek", "inning", "top_bottom", "game_type",
        "pitcher_hand", "batter_hand", "pitcher_team_id", "batter_team_id",
        "count_state", "pitcher_style_cluster", "stadium_owner_team"
    ]
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Exclude H2H_matchup raw string, keep H2H_matchup_te
    exclude = [ID_COL, TARGET_COL, "season", "is_abs_era", "pitcher_id", "batter_id", "sample_weight", "H2H_matchup"] + CAT_COLS
    num_cols = [c for c in num_cols if c not in exclude]
    
    print(f"Number of Categorical features: {len(CAT_COLS)}")
    print(f"Number of Numerical features: {len(num_cols)}")
    
    cat_maps = {}
    cat_cardinalities = []
    for c in CAT_COLS:
        df[c] = df[c].fillna("Unknown").astype(str)
        unique_vals = df[c].unique()
        mapping = {v: i for i, v in enumerate(unique_vals)}
        cat_maps[c] = mapping
        df[c] = df[c].map(mapping)
        cat_cardinalities.append(len(unique_vals))
        
    num_medians = {}
    for c in num_cols:
        med = df[c].median()
        if pd.isna(med): med = 0.0
        num_medians[c] = med
        df[c] = df[c].fillna(med)
        
    X_cat = df[CAT_COLS].values.astype(np.int64)
    X_num = df[num_cols].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32)
    
    print("Training XGBoost with OOF TE...")
    dtrain_xgb = xgb.DMatrix(df[CAT_COLS + num_cols], label=y, weight=sample_weights)
    xgb_params = {
        'objective': 'binary:logistic', 'eval_metric': 'logloss', 'learning_rate': 0.05,
        'max_depth': 6, 'min_child_weight': 10, 'subsample': 0.8, 'colsample_bytree': 0.8,
        'tree_method': 'hist', 'nthread': 8, 'seed': 42
    }
    model_xgb = xgb.train(xgb_params, dtrain_xgb, num_boost_round=400)
    
    print("Training LightGBM with OOF TE...")
    dtrain_lgb = lgb.Dataset(df[CAT_COLS + num_cols], label=y, weight=sample_weights)
    lgb_params = {
        'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.05,
        'num_leaves': 63, 'max_depth': 6, 'min_child_samples': 50,
        'subsample': 0.8, 'colsample_bytree': 0.8, 'random_state': 42,
        'n_jobs': 8
    }
    model_lgb = lgb.train(lgb_params, dtrain_lgb, num_boost_round=400)
    
    print("Training PyTorch FT-Transformer...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    train_ds = TabularWeightedDataset(X_cat, X_num, y, sample_weights)
    train_loader = DataLoader(train_ds, batch_size=8192, shuffle=True)
    
    pt_model = TabularTransformer(cat_cardinalities, len(num_cols), d_model=32, nhead=4, num_layers=2).to(device)
    optimizer = optim.AdamW(pt_model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(reduction='none')
    
    epochs = 6
    for ep in range(epochs):
        pt_model.train()
        train_loss = 0.0
        for x_cat_b, x_num_b, y_b, w_b in train_loader:
            x_cat_b, x_num_b, y_b, w_b = x_cat_b.to(device), x_num_b.to(device), y_b.to(device), w_b.to(device)
            optimizer.zero_grad()
            preds = pt_model(x_cat_b, x_num_b)
            loss = criterion(preds, y_b)
            weighted_loss = (loss * w_b).mean()
            weighted_loss.backward()
            optimizer.step()
            train_loss += weighted_loss.item()
        print(f"  FT-Transformer Epoch {ep+1}/{epochs} | Loss: {train_loss/len(train_loader):.4f}")
        
    MODEL_DIR = os.path.join(BASE_DIR, "baseline_submit", "model")
    os.makedirs(os.path.join(MODEL_DIR, "pytorch_folds"), exist_ok=True)
    
    torch.save(pt_model.state_dict(), os.path.join(MODEL_DIR, "pytorch_folds", "pytorch_v5.pt"))
    
    pipeline = {
        "trackman_meta_dict": meta_dict,
        "pitcher_cluster_dict": pitcher_cluster_dict,
        "zscore_stats": zscore_stats,
        "te_dicts": te_dicts,
        "cat_cols": CAT_COLS,
        "num_cols": num_cols,
        "cat_maps": cat_maps,
        "num_medians": num_medians,
        "cat_cardinalities": cat_cardinalities,
        "model_xgb": model_xgb,
        "model_lgb": model_lgb,
        "w_gbdt": 0.10,
        "w_pt": 0.90
    }
    
    PIPELINE_PATH = os.path.join(MODEL_DIR, "v5_pipeline.pkl")
    joblib.dump(pipeline, PIPELINE_PATH)
    print(f"Saved V5 Pipeline to {PIPELINE_PATH}")

if __name__ == "__main__":
    train_v5()
