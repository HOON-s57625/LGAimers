import os
import sys
import time
# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import zipfile
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
from sklearn.model_selection import KFold
# pyrefly: ignore [missing-import]
from sklearn.isotonic import IsotonicRegression

# pyrefly: ignore [missing-import]
from catboost import CatBoostRegressor 
# pyrefly: ignore [missing-import]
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

def fit_custom_preprocessor(df, cat_cols, num_cols):
    cat_maps = {}
    for c in cat_cols:
        unique_vals = list(df[c].astype(str).unique())
        cat_maps[c] = {val: idx for idx, val in enumerate(unique_vals)}
        
    num_medians = {}
    for c in num_cols:
        med = float(df[c].median())
        num_medians[c] = 0.0 if np.isnan(med) else med
        
    return cat_maps, num_medians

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

def run_catboost_only_pipeline():
    print("=== Step 1. Loading Trackman Meta & Train Data ===")
    trackman_meta_dict, _ = build_trackman_meta_dict(os.path.join(DATA_DIR, "trackman_history.csv"))
    train_raw = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig")
    
    print("Engineering features...")
    df = engineer_features(train_raw, trackman_meta_dict)
    
    ignore_cols = [ID_COL, TARGET_COL]
    feature_cols = [c for c in df.columns if c not in ignore_cols]
    num_cols = [c for c in feature_cols if c not in CAT_COLS]
    y_all = df[TARGET_COL].values.astype(float)
    
    cat_maps, num_medians = fit_custom_preprocessor(df, CAT_COLS, num_cols)
    X_full = transform_custom_preprocessor(df, CAT_COLS, num_cols, cat_maps, num_medians)
    
    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    oof_cb_d8 = np.zeros(len(df), dtype=float)
    oof_cb_d6 = np.zeros(len(df), dtype=float)
    
    catboost_models = []
    
    print("\n=== Step 2. 5-Fold CatBoost-Only Cross Validation ===")
    t_start = time.time()
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_full, y_all)):
        print(f"\n[CatBoost Only] Fold {fold + 1} / {n_splits} Start...")
        X_train_f, y_train_f = X_full.iloc[train_idx], y_all[train_idx]
        X_val_f, y_val_f = X_full.iloc[val_idx], y_all[val_idx]
        
        # CatBoost Depth 8
        t0 = time.time()
        cb_d8 = CatBoostRegressor(
            iterations=350, learning_rate=0.05, depth=8, random_seed=42 + fold, verbose=0, loss_function="RMSE", task_type="GPU", thread_count=4
        )
        cb_d8.fit(X_train_f, y_train_f, cat_features=CAT_COLS)
        p_d8 = clip_prob(cb_d8.predict(X_val_f))
        oof_cb_d8[val_idx] = p_d8
        _, _, s_d8 = calculate_bss(y_val_f, p_d8)
        print(f"  Fold {fold+1} CatBoost Depth 8 | Val BSS: {s_d8:.2f} ({time.time()-t0:.1f}s)")
        
        # CatBoost Depth 6
        t0 = time.time()
        cb_d6 = CatBoostRegressor(
            iterations=350, learning_rate=0.06, depth=6, random_seed=2024 + fold, verbose=0, loss_function="RMSE", task_type="GPU", thread_count=4
        )
        cb_d6.fit(X_train_f, y_train_f, cat_features=CAT_COLS)
        p_d6 = clip_prob(cb_d6.predict(X_val_f))
        oof_cb_d6[val_idx] = p_d6
        _, _, s_d6 = calculate_bss(y_val_f, p_d6)
        print(f"  Fold {fold+1} CatBoost Depth 6 | Val BSS: {s_d6:.2f} ({time.time()-t0:.1f}s)")
        
        catboost_models.append({"CatBoost_Depth8": cb_d8, "CatBoost_Depth6": cb_d6})

    _, _, oof_d8_score = calculate_bss(y_all, oof_cb_d8)
    _, _, oof_d6_score = calculate_bss(y_all, oof_cb_d6)
    print(f"\n[CatBoost Depth 8 OOF BSS Score]: {oof_d8_score:.2f}")
    print(f"[CatBoost Depth 6 OOF BSS Score]: {oof_d6_score:.2f}")

    # CatBoost Blend (60% Depth 8 + 40% Depth 6)
    cb_blend_raw = clip_prob(0.60 * oof_cb_d8 + 0.40 * oof_cb_d6)
    _, _, cb_raw_score = calculate_bss(y_all, cb_blend_raw)
    print(f"[CatBoost Dual-Depth Blend Raw OOF BSS Score]: {cb_raw_score:.2f}")

    print("\n=== Step 3. Fitting Isotonic Probability Calibration on CatBoost Only ===")
    calibrator = IsotonicRegression(y_min=1e-5, y_max=1-1e-5, out_of_bounds='clip')
    calibrator.fit(cb_blend_raw, y_all)
    
    cb_calibrated = clip_prob(calibrator.transform(cb_blend_raw))
    _, _, final_cb_score = calculate_bss(y_all, cb_calibrated)
    print(f"[100% CatBoost Only 5-Fold Calibrated OOF BSS Score]: {final_cb_score:.2f}")
    print(f"Completed in {time.time()-t_start:.1f}s")

    print("\n=== Step 4. Saving CatBoost Only Artifacts & Zip ===")
    os.makedirs(MODEL_DIR, exist_ok=True)
    cb_pipeline_artifact = {
        "cat_maps": cat_maps,
        "num_medians": num_medians,
        "catboost_models": catboost_models,
        "w_d8": 0.60,
        "w_d6": 0.40,
        "calibrator": calibrator,
        "cat_cols": CAT_COLS,
        "num_cols": num_cols,
        "trackman_meta_dict": trackman_meta_dict
    }
    
    cb_save_path = os.path.join(MODEL_DIR, "catboost_only_pipeline.pkl")
    joblib.dump(cb_pipeline_artifact, cb_save_path, compress=3)
    
    # Test prediction
    test_raw = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig")
    test_df = engineer_features(test_raw, trackman_meta_dict)
    X_test = transform_custom_preprocessor(test_df, CAT_COLS, num_cols, cat_maps, num_medians)
    
    test_cb_d8 = np.zeros(len(test_df), dtype=float)
    test_cb_d6 = np.zeros(len(test_df), dtype=float)
    
    for fold_m in catboost_models:
        test_cb_d8 += clip_prob(fold_m["CatBoost_Depth8"].predict(X_test)) / n_splits
        test_cb_d6 += clip_prob(fold_m["CatBoost_Depth6"].predict(X_test)) / n_splits
        
    test_blend = clip_prob(0.60 * test_cb_d8 + 0.40 * test_cb_d6)
    test_final = clip_prob(calibrator.transform(test_blend))
    
    sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    sub[TARGET_COL] = test_final
    sub_path = os.path.join(SUBMIT_DIR, "submission_catboost_only.csv")
    sub.to_csv(sub_path, index=False)
    
    # Create submit_catboost_only.zip
    zip_path = "submit_catboost_only.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(SUBMIT_DIR):
            for file in files:
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, SUBMIT_DIR)
                z.write(full_p, rel_p)

    print(f"Created {zip_path}! Size: {os.path.getsize(zip_path) / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    run_catboost_only_pipeline()
