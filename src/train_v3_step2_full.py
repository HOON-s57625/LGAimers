import os
import time
import joblib
import zipfile
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from feature_engineering import build_trackman_meta_dict, engineer_features

DATA_DIR = "./baseline/open/data"
MODEL_DIR = "./baseline/open/baseline_submit/model"
SUBMIT_DIR = "./baseline/open/baseline_submit"

ID_COL = "row_id"
TARGET_COL = "control_success"

CAT_COLS = [
    "game_month", "game_dayofweek", "inning", "top_bottom", "game_type", 
    "base_state", "pitcher_hand", "batter_hand", "count_state",
    "pitcher_team_id", "batter_team_id"
]

def get_num_cols(df):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude = [ID_COL, TARGET_COL, "season", "is_abs_era", "pitcher_id", "batter_id"] + CAT_COLS
    return [c for c in num_cols if c not in exclude]

def transform_custom_preprocessor(df, cat_cols, num_cols, cat_maps, num_medians):
    out_dict = {}
    for c in cat_cols:
        mapping = cat_maps[c]
        vals = df[c].astype(str).values
        out_dict[c] = np.array([mapping.get(v, -1) for v in vals], dtype=int)
    for c in num_cols:
        med = num_medians[c]
        vals = df[c].values.astype(np.float32)
        out_dict[c] = np.where(np.isnan(vals), med, vals)
    return pd.DataFrame(out_dict)

class TabularDataset(Dataset):
    def __init__(self, X_cat, X_num, y=None):
        self.X_cat = torch.tensor(X_cat, dtype=torch.long)
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1) if y is not None else None
    def __len__(self): return len(self.X_cat)
    def __getitem__(self, idx):
        if self.y is not None: return self.X_cat[idx], self.X_num[idx], self.y[idx]
        return self.X_cat[idx], self.X_num[idx]

class PyTorchTabularResNet(nn.Module):
    def __init__(self, cat_cardinalities, emb_dims, num_features):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(max(c+3, 4), d) for c, d in zip(cat_cardinalities, emb_dims)])
        in_dim = sum(emb_dims) + num_features
        self.batch_norm_num = nn.BatchNorm1d(num_features)
        self.input_layer = nn.Sequential(nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.25))
        self.res_block = nn.Sequential(nn.Linear(256, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.25), nn.Linear(256, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.25))
        self.head = nn.Sequential(nn.Linear(256, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.2), nn.Linear(128, 1))
    def forward(self, x_cat, x_num):
        emb_outs = [emb(torch.clamp(x_cat[:, i]+1, 0, emb.num_embeddings-1)) for i, emb in enumerate(self.embeddings)]
        x_all = torch.cat([torch.cat(emb_outs, 1), self.batch_norm_num(x_num)], 1)
        h = self.input_layer(x_all)
        return self.head(h + self.res_block(h))

def run_v3_step2_full():
    print("=== V3 Step 2: Full Training on 100% Data (2019~2024) ===")
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    trackman_meta_dict, _ = build_trackman_meta_dict(os.path.join(DATA_DIR, "trackman_history.csv"))
    
    print("Loading train.csv...")
    train_raw = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig")
    df = engineer_features(train_raw, trackman_meta_dict)
    
    num_cols = get_num_cols(df)
    
    print("Building preprocessors...")
    cat_maps = {}
    for c in CAT_COLS:
        unique_vals = df[c].astype(str).unique()
        cat_maps[c] = {v: i for i, v in enumerate(unique_vals)}
        
    num_medians = {c: df[c].median() for c in num_cols}
    X_full = transform_custom_preprocessor(df, CAT_COLS, num_cols, cat_maps, num_medians)
    y_full = df[TARGET_COL].values
    
    print(f"Full Train size: {len(X_full)}")
    
    # 1. Train XGBoost
    print("Training XGBoost (Full Data)...")
    dtrain_xgb = xgb.DMatrix(X_full, label=y_full)
    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'learning_rate': 0.05,
        'max_depth': 6,
        'tree_method': 'hist',
        'random_state': 42
    }
    model_xgb = xgb.train(xgb_params, dtrain_xgb, num_boost_round=100)
    
    # 2. Train LightGBM
    print("Training LightGBM (Full Data)...")
    lgb_train = lgb.Dataset(X_full, y_full)
    lgb_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.05,
        'num_leaves': 63,
        'random_state': 42
    }
    model_lgb = lgb.train(lgb_params, lgb_train, num_boost_round=60)
    
    # 3. Train PyTorch
    print("Training PyTorch (Full Data, 6 Epochs)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_cat_np = X_full[CAT_COLS].values.astype(np.int64)
    X_num_np = X_full[num_cols].values.astype(np.float32)
    
    cat_cardinalities = [int(df[c].nunique()) + 1 for c in CAT_COLS]
    emb_dims = [min(32, max(4, (card + 1) // 2)) for card in cat_cardinalities]
    
    pt_model = PyTorchTabularResNet(cat_cardinalities, emb_dims, len(num_cols)).to(device)
    train_loader = DataLoader(TabularDataset(X_cat_np, X_num_np, y_full), batch_size=4096, shuffle=True)
    
    optimizer = torch.optim.AdamW(pt_model.parameters(), lr=3e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=6)
    criterion = nn.BCEWithLogitsLoss()
    
    pt_model.train()
    for epoch in range(6):
        t0 = time.time()
        for xc, xn, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(pt_model(xc.to(device), xn.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()
        print(f"  PyTorch Epoch {epoch+1}/6 done in {time.time()-t0:.1f}s")
        
    print("\n=== Saving Models and V3 Pipeline Artifact ===")
    torch_models_dir = os.path.join(MODEL_DIR, "pytorch_folds")
    os.makedirs(torch_models_dir, exist_ok=True)
    torch.save(pt_model.state_dict(), os.path.join(torch_models_dir, "pytorch_full.pt"))
    
    w_gbdt = 0.10
    w_pt = 0.90
    
    pipeline_artifact = {
        "cat_maps": cat_maps,
        "num_medians": num_medians,
        "model_xgb": model_xgb,
        "model_lgb": model_lgb,
        "w_gbdt": w_gbdt,
        "w_pt": w_pt,
        "cat_cols": CAT_COLS,
        "num_cols": num_cols,
        "trackman_meta_dict": trackman_meta_dict,
        "cat_cardinalities": cat_cardinalities,
        "emb_dims": emb_dims
    }
    
    save_path = os.path.join(MODEL_DIR, "v3_pipeline.pkl")
    joblib.dump(pipeline_artifact, save_path, compress=3)
    print(f"Saved V3 Pipeline to {save_path}")

if __name__ == "__main__":
    run_v3_step2_full()
