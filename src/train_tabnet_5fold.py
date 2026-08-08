import os
import sys
import time
# pyrefly: ignore [missing-import]
import joblib
import zipfile
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.isotonic import IsotonicRegression

# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
from pytorch_tabnet.tab_model import TabNetRegressor

from feature_engineering import build_trackman_meta_dict, engineer_features

def print(*args, **kwargs):
    kwargs['flush'] = True
    import builtins
    builtins.print(*args, **kwargs)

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

def run_tabnet_5fold_pipeline():
    print("=== Step 1. Loading Pre-trained GBDT 5-Fold Pipeline & Data ===")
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
    y_all = df[TARGET_COL].values.astype(float)
    X_full = transform_custom_preprocessor(df, cat_cols, num_cols, cat_maps, num_medians)
    
    # Feature matrix column order (Categorical first, then Numerical)
    feature_cols = cat_cols + num_cols
    X_arr = X_full[feature_cols].values.astype(np.float32)
    
    cat_idxs = [i for i in range(len(cat_cols))]
    cat_dims = [int(X_full[c].max()) + 2 for c in cat_cols]
    cat_emb_dims = [min(16, max(4, (d + 1) // 2)) for d in cat_dims]

    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    print("\n=== Step 2. Predicting Clean GBDT 5-Fold OOF Predictions ===")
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

    _, _, gbdt_oof_score = calculate_bss(y_all, gbdt_oof_pred)
    print(f"Clean GBDT 5-Fold OOF BSS Score: {gbdt_oof_score:.2f}")

    print("\n=== Step 3. Training Google TabNet 5-Fold Out-Of-Fold ===")
    tabnet_oof_pred = np.zeros(len(df), dtype=float)
    tabnet_fold_models = []
    t_start = time.time()

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_arr, y_all)):
        t0 = time.time()
        print(f"[Google TabNet 5-Fold] Training Fold {fold+1} / {n_splits}...")
        X_tr, y_tr = X_arr[train_idx], y_all[train_idx].reshape(-1, 1)
        X_va, y_va = X_arr[val_idx], y_all[val_idx].reshape(-1, 1)
        
        tabnet = TabNetRegressor(
            n_d=24, n_a=24, n_steps=3, gamma=1.3,
            cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=cat_emb_dims,
            n_independent=2, n_shared=2, lambda_sparse=1e-4,
            optimizer_fn=torch.optim.Adam,
            optimizer_params=dict(lr=2e-2),
            scheduler_params=dict(step_size=5, gamma=0.8),
            scheduler_fn=torch.optim.lr_scheduler.StepLR,
            mask_type='entmax',
            verbose=0
        )
        
        tabnet.fit(
            X_train=X_tr, y_train=y_tr,
            eval_set=[(X_va, y_va)],
            eval_name=['val'],
            eval_metric=['rmse'],
            max_epochs=4,
            patience=2,
            batch_size=16384,
            virtual_batch_size=1024,
            num_workers=0,
            drop_last=False
        )
        
        val_preds = clip_prob(tabnet.predict(X_va).flatten())
        tabnet_oof_pred[val_idx] = val_preds
        tabnet_fold_models.append(tabnet)
        
        _, _, tn_fold_score = calculate_bss(y_all[val_idx], val_preds)
        print(f"  [TabNet Fold {fold+1}] Val BSS: {tn_fold_score:.2f} ({time.time()-t0:.1f}s)")

    _, _, tabnet_oof_score = calculate_bss(y_all, tabnet_oof_pred)
    print(f"\n[Clean 5-Fold Google TabNet OOF BSS Score]: {tabnet_oof_score:.2f} (Total: {time.time()-t_start:.1f}s)")

    print("\n=== Step 4. Hybrid Blend (85% GBDT + 15% Google TabNet) ===")
    w_gbdt = 0.85
    w_tn = 0.15
    hybrid_oof = clip_prob(w_gbdt * gbdt_oof_pred + w_tn * tabnet_oof_pred)
    _, _, hybrid_raw_score = calculate_bss(y_all, hybrid_oof)
    print(f"Clean Hybrid Raw OOF BSS Score: {hybrid_raw_score:.2f}")

    print("\n=== Step 5. Fitting Isotonic Probability Calibration on Clean Hybrid OOF ===")
    hybrid_calibrator = IsotonicRegression(y_min=1e-5, y_max=1-1e-5, out_of_bounds='clip')
    hybrid_calibrator.fit(hybrid_oof, y_all)
    
    calibrated_hybrid_oof = clip_prob(hybrid_calibrator.transform(hybrid_oof))
    _, _, final_clean_score = calculate_bss(y_all, calibrated_hybrid_oof)
    print(f"[BEST] Clean Hybrid (GBDT + Google TabNet) OOF BSS Score: {final_clean_score:.2f}")

    print("\n=== Step 6. Saving TabNet 5-Fold Artifacts ===")
    tabnet_models_dir = os.path.join(MODEL_DIR, "tabnet_folds")
    os.makedirs(tabnet_models_dir, exist_ok=True)
    for idx, model in enumerate(tabnet_fold_models):
        model.save_model(os.path.join(tabnet_models_dir, f"tabnet_fold_{idx}"))

    clean_hybrid_artifact = {
        "cat_maps": cat_maps,
        "num_medians": num_medians,
        "trained_gbdt_models": trained_gbdt_models,
        "gbdt_weights": gbdt_weights,
        "tabnet_fold_models": tabnet_fold_models,
        "w_gbdt": w_gbdt,
        "w_tn": w_tn,
        "calibrator": hybrid_calibrator,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "feature_cols": feature_cols,
        "trackman_meta_dict": trackman_meta_dict
    }
    
    clean_save_path = os.path.join(MODEL_DIR, "tabnet_hybrid_pipeline.pkl")
    joblib.dump(clean_hybrid_artifact, clean_save_path, compress=3)
    print(f"Saved TabNet Hybrid Pipeline artifact to {clean_save_path}")

    print("\n=== Step 7. Inference on test.csv & Creating submit_hybrid_tabnet.zip ===")
    test_raw = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig")
    test_df = engineer_features(test_raw, trackman_meta_dict)
    X_test_full = transform_custom_preprocessor(test_df, cat_cols, num_cols, cat_maps, num_medians)
    X_test_arr = X_test_full[feature_cols].values.astype(np.float32)

    # Test GBDT
    test_gbdt = np.zeros(len(test_df), dtype=float)
    for fold_models in trained_gbdt_models:
        for m_name, model in fold_models.items():
            w = gbdt_weights.get(m_name, 0.0)
            if w > 0:
                pred_m = clip_prob(model.predict(X_test_full))
                test_gbdt += (pred_m * w) / n_splits
    if total_w > 0:
        test_gbdt /= total_w
    test_gbdt = clip_prob(test_gbdt)

    # Test TabNet
    test_tn = np.zeros(len(test_df), dtype=float)
    for tn_model in tabnet_fold_models:
        test_tn += clip_prob(tn_model.predict(X_test_arr).flatten()) / n_splits
    test_tn = clip_prob(test_tn)

    # Hybrid Blend & Isotonic Calibration
    test_hybrid_raw = clip_prob(w_gbdt * test_gbdt + w_tn * test_tn)
    test_final = clip_prob(hybrid_calibrator.transform(test_hybrid_raw))

    sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    sub[TARGET_COL] = test_final
    sub_path = os.path.join(SUBMIT_DIR, "submission_tabnet.csv")
    sub.to_csv(sub_path, index=False)
    print(f"Saved TabNet Hybrid submission to {sub_path}")

    # Zip
    zip_path = "submit_hybrid_tabnet.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(SUBMIT_DIR):
            for file in files:
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, SUBMIT_DIR)
                z.write(full_p, rel_p)

    sz_dir = "SUBMIT_ZIPS"
    os.makedirs(sz_dir, exist_ok=True)
    import shutil
    shutil.copyfile(zip_path, os.path.join(sz_dir, "submit_hybrid_tabnet.zip"))
    print(f"Created {zip_path}! Size: {os.path.getsize(zip_path) / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    run_tabnet_5fold_pipeline()
