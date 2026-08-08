import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from feature_engineering import build_trackman_meta_dict, engineer_features

DATA_DIR = "./baseline/open/data"
MODEL_DIR = "./baseline/open/baseline_submit/model"

ID_COL = "row_id"
TARGET_COL = "control_success"

# Exclude season, is_abs_era, pitcher_success_bin
CAT_COLS = [
    "game_month", "game_dayofweek", "inning", "top_bottom", "game_type", 
    "base_state", "pitcher_hand", "batter_hand", "count_state",
    "pitcher_team_id", "batter_team_id"
]

def calculate_bss(y_true, y_pred):
    r = y_true.mean()
    brier = ((y_pred - y_true) ** 2).mean()
    baseline_brier = r * (1 - r)
    score = max(0, 100000 * (1 - brier / baseline_brier))
    return brier, baseline_brier, score

def clip_prob(pred):
    return np.clip(pred, 1e-5, 1 - 1e-5)

def get_num_cols(df):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude ID, Target, and categorical columns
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

def train_pytorch(X_train_df, y_train, X_val_df, y_val, cat_cols, num_cols, epochs=6, batch_size=4096, lr=3e-3):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_cat_tr = X_train_df[cat_cols].values.astype(np.int64)
    X_num_tr = X_train_df[num_cols].values.astype(np.float32)
    X_cat_va = X_val_df[cat_cols].values.astype(np.int64)
    X_num_va = X_val_df[num_cols].values.astype(np.float32)
    
    cat_cardinalities = [int(max(X_train_df[c].max(), X_val_df[c].max())) + 1 for c in cat_cols]
    emb_dims = [min(32, max(4, (card + 1) // 2)) for card in cat_cardinalities]
    
    model = PyTorchTabularResNet(cat_cardinalities, emb_dims, len(num_cols)).to(device)
    train_loader = DataLoader(TabularDataset(X_cat_tr, X_num_tr, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TabularDataset(X_cat_va, X_num_va), batch_size=batch_size*2, shuffle=False)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()
    
    for epoch in range(epochs):
        model.train()
        for xc, xn, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xc.to(device), xn.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()
        
    model.eval()
    val_preds = []
    with torch.no_grad():
        for xc, xn in val_loader:
            preds = torch.sigmoid(model(xc.to(device), xn.to(device))).cpu().numpy().flatten()
            val_preds.append(preds)
    return model, clip_prob(np.concatenate(val_preds))

def run_v3_val_pipeline():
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
    
    print("Time-Series Split: Train (<=2023) / Val (2024)")
    train_mask = df["season"] <= 2023
    val_mask = df["season"] == 2024
    
    X_train = X_full[train_mask]
    y_train = df.loc[train_mask, TARGET_COL].values
    X_val = X_full[val_mask]
    y_val = df.loc[val_mask, TARGET_COL].values
    
    print(f"Train size: {len(X_train)}, Val size: {len(X_val)}")
    
    print("Training XGBoost...")
    dtrain_xgb = xgb.DMatrix(X_train, label=y_train)
    dval_xgb = xgb.DMatrix(X_val, label=y_val)
    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'learning_rate': 0.05,
        'max_depth': 6,
        'tree_method': 'hist',
        'random_state': 42
    }
    model_xgb = xgb.train(xgb_params, dtrain_xgb, num_boost_round=1500, evals=[(dval_xgb, 'val')], early_stopping_rounds=100, verbose_eval=100)
    xgb_preds = clip_prob(model_xgb.predict(dval_xgb))
    
    print("Training LightGBM...")
    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_val = lgb.Dataset(X_val, y_val, reference=lgb_train)
    lgb_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.05,
        'num_leaves': 63,
        'random_state': 42
    }
    model_lgb = lgb.train(lgb_params, lgb_train, num_boost_round=1500, valid_sets=[lgb_val], callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
    lgb_preds = clip_prob(model_lgb.predict(X_val))
    
    print("Training PyTorch...")
    model_pt, pt_preds = train_pytorch(X_train, y_train, X_val, y_val, CAT_COLS, num_cols, epochs=6)
    
    print("\n=== Validation Scores (2024 Hold-Out) ===")
    _, _, score_xgb = calculate_bss(y_val, xgb_preds)
    _, _, score_lgb = calculate_bss(y_val, lgb_preds)
    _, _, score_pt = calculate_bss(y_val, pt_preds)
    
    print(f"XGBoost BSS: {score_xgb:.2f}")
    print(f"LightGBM BSS: {score_lgb:.2f}")
    print(f"PyTorch BSS: {score_pt:.2f}")
    
    gbdt_preds = (xgb_preds + lgb_preds) / 2
    _, _, score_gbdt = calculate_bss(y_val, gbdt_preds)
    print(f"GBDT Ensemble BSS: {score_gbdt:.2f}")
    
    hybrid_preds = 0.85 * gbdt_preds + 0.15 * pt_preds
    _, _, score_hybrid = calculate_bss(y_val, hybrid_preds)
    print(f"Hybrid Ensemble (85% GBDT + 15% PT) BSS: {score_hybrid:.2f}")
    
    print("Fitting Platt Scaling...")
    calibrator = LogisticRegression()
    epsilon = 1e-5
    logit_val = np.log((hybrid_preds + epsilon) / (1 - hybrid_preds + epsilon)).reshape(-1, 1)
    calibrator.fit(logit_val, y_val)
    calibrated_preds = clip_prob(calibrator.predict_proba(logit_val)[:, 1])
    
    _, _, score_calibrated = calculate_bss(y_val, calibrated_preds)
    print(f"Final Calibrated BSS: {score_calibrated:.2f}")
    print("Validation Pipeline Complete.")

if __name__ == "__main__":
    run_v3_val_pipeline()
