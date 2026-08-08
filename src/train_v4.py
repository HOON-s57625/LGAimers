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
from feature_engineering import engineer_features, build_trackman_meta_dict, build_pitcher_cluster_dict, extract_zscore_stats

ID_COL = "row_id"
TARGET_COL = "control_success"

def train_v4():
    print("=== V4: Grandmaster Training with Rule Compliance and Sample Weighting ===")
    
    BASE_DIR = "./baseline/open"
    TRAIN_PATH = os.path.join(BASE_DIR, "data", "train.csv")
    TRACKMAN_PATH = os.path.join(BASE_DIR, "data", "trackman_history.csv")
    
    meta_dict, _ = build_trackman_meta_dict(TRACKMAN_PATH)
    
    print("Loading train.csv...")
    df = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
    
    # 1. Z-Score Rule Compliance (Extract 2024 stats before transforming)
    zscore_stats = extract_zscore_stats(df)
    
    # 2. Pitcher Arsenal Clustering (V4 New Feature)
    pitcher_cluster_dict = build_pitcher_cluster_dict(df)
    
    # 3. Engineer Features
    df = engineer_features(df, meta_dict, pitcher_cluster_dict, zscore_stats)
    
    # 4. Time-Decay Sample Weighting (User's Idea!)
    # Give significantly higher weight to 2024 (ABS era) and decay older seasons.
    weight_map = {2019: 0.2, 2020: 0.3, 2021: 0.4, 2022: 0.6, 2023: 0.8, 2024: 1.5}
    df["sample_weight"] = df["season"].map(weight_map).astype(np.float32)
    sample_weights = df["sample_weight"].values
    
    # Exclude non-features, especially "season", "pitcher_success_bin", "is_abs_era" to avoid 2025 shift!
    CAT_COLS = [
        "game_month", "game_dayofweek", "inning", "top_bottom", "game_type",
        "pitcher_hand", "batter_hand", "pitcher_team_id", "batter_team_id",
        "count_state", "base_state", "pitcher_style_cluster"
    ]
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude = [ID_COL, TARGET_COL, "season", "is_abs_era", "pitcher_id", "batter_id", "sample_weight"] + CAT_COLS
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
    
    # --- Train XGBoost ---
    print("Training XGBoost with Sample Weights...")
    dtrain_xgb = xgb.DMatrix(df[CAT_COLS + num_cols], label=y, weight=sample_weights)
    xgb_params = {
        'objective': 'binary:logistic', 'eval_metric': 'logloss', 'learning_rate': 0.05,
        'max_depth': 6, 'min_child_weight': 10, 'subsample': 0.8, 'colsample_bytree': 0.8,
        'tree_method': 'hist', 'nthread': 8, 'seed': 42
    }
    model_xgb = xgb.train(xgb_params, dtrain_xgb, num_boost_round=400)
    
    # --- Train LightGBM ---
    print("Training LightGBM with Sample Weights...")
    dtrain_lgb = lgb.Dataset(df[CAT_COLS + num_cols], label=y, weight=sample_weights)
    lgb_params = {
        'objective': 'binary', 'metric': 'binary_logloss', 'learning_rate': 0.05,
        'num_leaves': 63, 'max_depth': 6, 'min_child_samples': 50,
        'subsample': 0.8, 'colsample_bytree': 0.8, 'random_state': 42,
        'n_jobs': 8
    }
    model_lgb = lgb.train(lgb_params, dtrain_lgb, num_boost_round=400)
    
    # --- Train PyTorch ---
    print("Training PyTorch with Sample Weights...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    emb_dims = [min(50, (c + 1) // 2) for c in cat_cardinalities]
    
    class PyTorchTabularResNet(nn.Module):
        def __init__(self, cat_cardinalities, emb_dims, num_features):
            super().__init__()
            self.embeddings = nn.ModuleList([nn.Embedding(max(c+3, 4), d) for c, d in zip(cat_cardinalities, emb_dims)])
            in_dim = sum(emb_dims) + num_features
            self.batch_norm_num = nn.BatchNorm1d(num_features)
            
            self.input_layer = nn.Sequential(
                nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.25)
            )
            self.res_block = nn.Sequential(
                nn.Linear(256, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.25),
                nn.Linear(256, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.25)
            )
            self.head = nn.Sequential(
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.2),
                nn.Linear(128, 1)
            )

        def forward(self, x_cat, x_num):
            emb_outs = [emb(torch.clamp(x_cat[:, i]+1, 0, emb.num_embeddings-1)) for i, emb in enumerate(self.embeddings)]
            x_all = torch.cat([torch.cat(emb_outs, 1), self.batch_norm_num(x_num)], 1)
            h = self.input_layer(x_all)
            return self.head(h + self.res_block(h))
            
    class TabularWeightedDataset(Dataset):
        def __init__(self, X_cat, X_num, y, w):
            self.X_cat = torch.tensor(X_cat, dtype=torch.long)
            self.X_num = torch.tensor(X_num, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
            self.w = torch.tensor(w, dtype=torch.float32).unsqueeze(1)
        def __len__(self): return len(self.X_cat)
        def __getitem__(self, idx): return self.X_cat[idx], self.X_num[idx], self.y[idx], self.w[idx]

    train_ds = TabularWeightedDataset(X_cat, X_num, y, sample_weights)
    train_loader = DataLoader(train_ds, batch_size=8192, shuffle=True)
    
    pt_model = PyTorchTabularResNet(cat_cardinalities, emb_dims, len(num_cols)).to(device)
    optimizer = optim.AdamW(pt_model.parameters(), lr=1e-3, weight_decay=1e-4)
    # Use unreduced BCE loss to apply weights manually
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
            weighted_loss = (loss * w_b).mean() # Apply sample weight
            weighted_loss.backward()
            optimizer.step()
            train_loss += weighted_loss.item()
        print(f"  PyTorch Epoch {ep+1}/{epochs} | Weighted Loss: {train_loss/len(train_loader):.4f}")
        
    MODEL_DIR = os.path.join(BASE_DIR, "baseline_submit", "model")
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(os.path.join(MODEL_DIR, "pytorch_folds"), exist_ok=True)
    
    torch.save(pt_model.state_dict(), os.path.join(MODEL_DIR, "pytorch_folds", "pytorch_full.pt"))
    
    pipeline = {
        "trackman_meta_dict": meta_dict,
        "pitcher_cluster_dict": pitcher_cluster_dict,
        "zscore_stats": zscore_stats,
        "cat_cols": CAT_COLS,
        "num_cols": num_cols,
        "cat_maps": cat_maps,
        "num_medians": num_medians,
        "cat_cardinalities": cat_cardinalities,
        "emb_dims": emb_dims,
        "model_xgb": model_xgb,
        "model_lgb": model_lgb,
        "w_gbdt": 0.10,
        "w_pt": 0.90
    }
    
    PIPELINE_PATH = os.path.join(MODEL_DIR, "v4_pipeline.pkl")
    joblib.dump(pipeline, PIPELINE_PATH)
    print(f"Saved V4 Pipeline to {PIPELINE_PATH}")

if __name__ == "__main__":
    train_v4()
