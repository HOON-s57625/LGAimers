import os
import sys
import time
import joblib
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression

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
    "top_bottom", "game_type", "base_state", "pitcher_hand", "batter_hand", "count_state",
    "pitcher_id", "batter_id", "pitcher_team_id", "batter_team_id",
    "pitcher_count_combo", "batter_count_combo", "pitcher_batter_combo"
]

def calculate_bss(y_true, y_pred):
    r = y_true.mean()
    brier = ((y_pred - y_true) ** 2).mean()
    baseline_brier = r * (1 - r)
    score = max(0, 100000 * (1 - brier / baseline_brier))
    return brier, baseline_brier, score

def clip_prob(pred):
    return np.clip(pred, 1e-5, 1 - 1e-5)

def transform_custom_preprocessor(df, cat_cols, num_cols, cat_maps, num_medians):
    out_dict = {}
    for c in cat_cols:
        mapping = cat_maps[c]
        vals = df[c].astype(str).values
        encoded = np.array([mapping.get(v, -1) for v in vals], dtype=int)
        out_dict[c] = encoded
        
    for c in num_cols:
        med = num_medians[c]
        vals = df[c].values.astype(np.float32)
        vals = np.where(np.isnan(vals), med, vals)
        out_dict[c] = vals
        
    return pd.DataFrame(out_dict)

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

class PyTorchTabularResNet(nn.Module):
    def __init__(self, cat_cardinalities, emb_dims, num_features):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=max(cardinality + 3, 4), embedding_dim=dim)
            for cardinality, dim in zip(cat_cardinalities, emb_dims)
        ])
        
        total_emb_dim = sum(emb_dims)
        self.batch_norm_num = nn.BatchNorm1d(num_features)
        in_dim = total_emb_dim + num_features
        
        self.input_layer = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.25)
        )
        
        # Residual Block
        self.res_block = nn.Sequential(
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.25)
        )
        
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
            # Sigmoid is removed for BCEWithLogitsLoss
        )

    def forward(self, x_cat, x_num):
        emb_outs = []
        for i, emb in enumerate(self.embeddings):
            cat_val = torch.clamp(x_cat[:, i] + 1, min=0, max=emb.num_embeddings - 1)
            emb_outs.append(emb(cat_val))
            
        x_emb = torch.cat(emb_outs, dim=1)
        x_num_norm = self.batch_norm_num(x_num)
        
        x_all = torch.cat([x_emb, x_num_norm], dim=1)
        h = self.input_layer(x_all)
        h = h + self.res_block(h)
        return self.head(h)

def train_pytorch_fold(X_train_df, y_train, X_val_df, y_val, cat_cols, num_cols, epochs=4, batch_size=4096, lr=3e-3):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    X_cat_tr = X_train_df[cat_cols].values.astype(np.int64)
    X_num_tr = X_train_df[num_cols].values.astype(np.float32)
    
    X_cat_va = X_val_df[cat_cols].values.astype(np.int64)
    X_num_va = X_val_df[num_cols].values.astype(np.float32)
    
    cat_cardinalities = [int(max(X_train_df[c].max(), X_val_df[c].max())) + 1 for c in cat_cols]
    emb_dims = [min(32, max(4, (card + 1) // 2)) for card in cat_cardinalities]
    num_features = len(num_cols)
    
    model = PyTorchTabularResNet(cat_cardinalities, emb_dims, num_features).to(device)
    
    train_ds = TabularDataset(X_cat_tr, X_num_tr, y_train)
    val_ds = TabularDataset(X_cat_va, X_num_va)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()
    
    for epoch in range(epochs):
        model.train()
        for x_cat_b, x_num_b, y_b in train_loader:
            x_cat_b = x_cat_b.to(device)
            x_num_b = x_num_b.to(device)
            y_b = y_b.to(device)
            
            optimizer.zero_grad()
            preds = model(x_cat_b, x_num_b)
            loss = criterion(preds, y_b)
            loss.backward()
            optimizer.step()
        
        scheduler.step()
            
    model.eval()
    val_preds_list = []
    with torch.no_grad():
        for x_cat_b, x_num_b in val_loader:
            x_cat_b = x_cat_b.to(device)
            x_num_b = x_num_b.to(device)
            # Apply sigmoid during evaluation since we removed it from the model
            preds = torch.sigmoid(model(x_cat_b, x_num_b)).cpu().numpy().flatten()
            val_preds_list.append(preds)
            
    val_preds = np.concatenate(val_preds_list)
    return model, clip_prob(val_preds)

def run_pytorch_5fold_pipeline():
    print("=== Step 1. Loading Feature Pipeline & Data ===")
    pipeline_path = os.path.join(MODEL_DIR, "ensemble_pipeline.pkl")
    if not os.path.exists(pipeline_path):
        print(f"Error: {pipeline_path} not found!")
        return

    pipeline = joblib.load(pipeline_path)
    cat_maps = pipeline["cat_maps"]
    num_medians = pipeline["num_medians"]
    cat_cols = pipeline["cat_cols"]
    num_cols = pipeline["num_cols"]
    trained_gbdt_models = pipeline["trained_fold_models"]
    gbdt_weights = pipeline["weights"]
    trackman_meta_dict = pipeline["trackman_meta_dict"]

    train_raw = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig")
    df = engineer_features(train_raw, trackman_meta_dict)
    
    # Add pitcher_success_bin
    df["pitcher_success_bin"] = np.digitize(df["asof_pitcher_success_rate_smoothed"].fillna(0.523), bins=np.linspace(0, 1, 20)).astype(str)
    
    y_all = df[TARGET_COL].values.astype(float)
    X_full = transform_custom_preprocessor(df, cat_cols, num_cols, cat_maps, num_medians)

    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    print("\n=== Step 2. Predicting Clean Out-Of-Fold GBDT Predictions ===")
    gbdt_oof_pred = np.zeros(len(df), dtype=float)
    total_w = sum(gbdt_weights.values())

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_full, y_all)):
        X_val_f = X_full.iloc[val_idx]
        fold_models = trained_gbdt_models[fold_idx]
        
        fold_pred = np.zeros(len(val_idx), dtype=float)
        for m_name, model in fold_models.items():
            w = gbdt_weights.get(m_name, 0.0)
            if w > 0:
                fold_pred += (clip_prob(model.predict(X_val_f)) * w)
        if total_w > 0:
            fold_pred /= total_w
        gbdt_oof_pred[val_idx] = clip_prob(fold_pred)

    brier, base_brier, gbdt_oof_score = calculate_bss(y_all, gbdt_oof_pred)
    print(f"Clean GBDT 5-Fold OOF BSS Score: {gbdt_oof_score:.2f}")

    print("\n=== Step 3. Training Clean 5-Fold PyTorch ResNet Neural Network ===")
    pytorch_oof_pred = np.zeros(len(df), dtype=float)
    pytorch_fold_models = []
    t_start = time.time()

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_full, y_all)):
        t0 = time.time()
        print(f"[PyTorch 5-Fold] Training Fold {fold+1} / {n_splits}...")
        X_train_f, y_train_f = X_full.iloc[train_idx], y_all[train_idx]
        X_val_f, y_val_f = X_full.iloc[val_idx], y_all[val_idx]
        
        pt_model, pt_val_preds = train_pytorch_fold(
            X_train_f, y_train_f, X_val_f, y_val_f, cat_cols, num_cols, epochs=8, batch_size=4096, lr=3e-3
        )
        pytorch_oof_pred[val_idx] = pt_val_preds
        pytorch_fold_models.append(pt_model)
        
        brier, base_brier, pt_fold_score = calculate_bss(y_val_f, pt_val_preds)
        print(f"  [PyTorch Fold {fold+1}] Val Brier: {brier:.6f} | Clean OOF BSS: {pt_fold_score:.2f} ({time.time()-t0:.1f}s)")

    brier, base_brier, pytorch_oof_score = calculate_bss(y_all, pytorch_oof_pred)
    print(f"\n[Clean 5-Fold PyTorch Out-Of-Fold BSS Score]: {pytorch_oof_score:.2f} (Total: {time.time()-t_start:.1f}s)")

    print("\n=== Step 4. Clean Hybrid Ensemble (85% GBDT + 15% PyTorch) ===")
    w_gbdt = 0.85
    w_pt = 0.15
    hybrid_oof = clip_prob(w_gbdt * gbdt_oof_pred + w_pt * pytorch_oof_pred)
    brier, base_brier, hybrid_raw_score = calculate_bss(y_all, hybrid_oof)
    print(f"Clean Hybrid Raw OOF BSS Score: {hybrid_raw_score:.2f}")

    print("\n=== Step 5. Fitting Logistic Regression (Platt Scaling) Calibration on Clean Hybrid OOF ===")
    hybrid_calibrator = LogisticRegression()
    # Logit transform probability for LogisticRegression to act as Platt Scaling
    epsilon = 1e-5
    logit_oof = np.log((hybrid_oof + epsilon) / (1 - hybrid_oof + epsilon)).reshape(-1, 1)
    hybrid_calibrator.fit(logit_oof, y_all)
    
    calibrated_hybrid_oof = hybrid_calibrator.predict_proba(logit_oof)[:, 1]
    calibrated_hybrid_oof = clip_prob(calibrated_hybrid_oof)
    
    brier, base_brier, final_clean_score = calculate_bss(y_all, calibrated_hybrid_oof)
    print(f"[100% Clean Leak-Free Hybrid (GBDT + PyTorch 5-Fold) OOF BSS Score]: {final_clean_score:.2f}")

    print("\n=== Step 6. Saving PyTorch 5-Fold Artifacts ===")
    torch_models_dir = os.path.join(MODEL_DIR, "pytorch_folds")
    os.makedirs(torch_models_dir, exist_ok=True)
    for idx, model in enumerate(pytorch_fold_models):
        torch.save(model.state_dict(), os.path.join(torch_models_dir, f"pytorch_fold_{idx}.pt"))

    clean_hybrid_artifact = {
        "cat_maps": cat_maps,
        "num_medians": num_medians,
        "trained_gbdt_models": trained_gbdt_models,
        "gbdt_weights": gbdt_weights,
        "pytorch_fold_models": pytorch_fold_models,
        "w_gbdt": w_gbdt,
        "w_pt": w_pt,
        "calibrator": hybrid_calibrator,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "trackman_meta_dict": trackman_meta_dict
    }
    
    clean_save_path = os.path.join(MODEL_DIR, "clean_hybrid_pipeline.pkl")
    joblib.dump(clean_hybrid_artifact, clean_save_path, compress=3)
    print(f"Saved Clean Hybrid Pipeline artifact to {clean_save_path}")

    print("\n=== Step 7. Inference on test.csv & Creating submit_hybrid_pytorch.zip ===")
    test_raw = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig")
    test_df = engineer_features(test_raw, trackman_meta_dict)
    
    # Add pitcher_success_bin
    test_df["pitcher_success_bin"] = np.digitize(test_df["asof_pitcher_success_rate_smoothed"].fillna(0.523), bins=np.linspace(0, 1, 20)).astype(str)
    
    X_test = transform_custom_preprocessor(test_df, cat_cols, num_cols, cat_maps, num_medians)

    # Test GBDT
    test_gbdt = np.zeros(len(test_df), dtype=float)
    for fold_models in trained_gbdt_models:
        for m_name, model in fold_models.items():
            w = gbdt_weights.get(m_name, 0.0)
            if w > 0:
                pred_m = clip_prob(model.predict(X_test))
                test_gbdt += (pred_m * w) / n_splits
    if total_w > 0:
        test_gbdt /= total_w
    test_gbdt = clip_prob(test_gbdt)

    # Test PyTorch (Ensemble across 5 PyTorch fold models)
    test_pt = np.zeros(len(test_df), dtype=float)
    X_cat_t = X_test[cat_cols].values.astype(np.int64)
    X_num_t = X_test[num_cols].values.astype(np.float32)
    test_ds = TabularDataset(X_cat_t, X_num_t)
    test_loader = DataLoader(test_ds, batch_size=8192, shuffle=False)

    for pt_model in pytorch_fold_models:
        pt_model.eval()
        pt_preds_list = []
        with torch.no_grad():
            for x_cat_b, x_num_b in test_loader:
                x_cat_b = x_cat_b.to("cuda" if torch.cuda.is_available() else "cpu")
                x_num_b = x_num_b.to("cuda" if torch.cuda.is_available() else "cpu")
                # Apply sigmoid during inference
                preds = torch.sigmoid(pt_model(x_cat_b, x_num_b)).cpu().numpy().flatten()
                pt_preds_list.append(preds)
        test_pt += np.concatenate(pt_preds_list) / n_splits

    test_pt = clip_prob(test_pt)

    # Hybrid Blend & Logistic Calibration (Platt Scaling)
    test_hybrid_raw = clip_prob(w_gbdt * test_gbdt + w_pt * test_pt)
    test_logit = np.log((test_hybrid_raw + epsilon) / (1 - test_hybrid_raw + epsilon)).reshape(-1, 1)
    test_final = hybrid_calibrator.predict_proba(test_logit)[:, 1]
    test_final = clip_prob(test_final)

    sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    sub[TARGET_COL] = test_final
    sub_path = os.path.join(SUBMIT_DIR, "submission_gemini_v2.csv")
    sub.to_csv(sub_path, index=False)
    print(f"Saved Gemini V2 Hybrid submission to {sub_path}")

    # Zip
    zip_path = "submit_hybrid_gemini_v2.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(SUBMIT_DIR):
            for file in files:
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, SUBMIT_DIR)
                z.write(full_p, rel_p)

    print(f"Created {zip_path}! Size: {os.path.getsize(zip_path) / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    run_pytorch_5fold_pipeline()
