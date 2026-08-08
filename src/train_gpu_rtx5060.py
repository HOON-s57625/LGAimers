import os
import sys
import time
import joblib
import zipfile
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from sklearn.isotonic import IsotonicRegression

from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from feature_engineering import build_trackman_meta_dict, engineer_features

DATA_DIR = "./baseline/open/data"
MODEL_DIR = "./baseline/open/baseline_submit/model"
SUBMIT_DIR = "./baseline/open/baseline_submit"

ID_COL = "row_id"
TARGET_COL = "control_success"

CAT_COLS = [
    "top_bottom", "game_type", "base_state", "pitcher_hand", "batter_hand", "count_state", "pitcher_success_bin"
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

def optimize_weights(val_preds_dict, y_val):
    model_names = list(val_preds_dict.keys())
    preds_matrix = np.column_stack([val_preds_dict[name] for name in model_names])
    
    def loss_func(weights):
        weights = weights / np.sum(weights)
        ens = np.dot(preds_matrix, weights)
        ens = clip_prob(ens)
        return ((ens - y_val) ** 2).mean()
    
    init_weights = np.ones(len(model_names)) / len(model_names)
    bounds = [(0, 1) for _ in range(len(model_names))]
    constraints = ({'type': 'eq', 'fun': lambda w: 1 - sum(w)})
    
    res = minimize(loss_func, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    best_weights = res.x / np.sum(res.x)
    return {name: float(w) for name, w in zip(model_names, best_weights)}

def run_rtx5060_gpu_pipeline():
    print("=== RTX 5060 GPU Accelerated 5-Fold Pipeline Start ===")
    t_start = time.time()
    
    trackman_meta_dict, _ = build_trackman_meta_dict(os.path.join(DATA_DIR, "trackman_history.csv"))
    train_raw = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig")
    df = engineer_features(train_raw, trackman_meta_dict)
    
    ignore_cols = [
        ID_COL, TARGET_COL, "season",
        "pitcher_id", "batter_id", "pitcher_team_id", "batter_team_id",
        "pitcher_count_combo", "batter_count_combo", "pitcher_batter_combo"
    ]
    feature_cols = [c for c in df.columns if c not in ignore_cols]
    y_all = df[TARGET_COL].values.astype(float)
    
    # Add pitcher_success_bin for clustering (밀접도)
    df["pitcher_success_bin"] = np.digitize(df["asof_pitcher_success_rate_smoothed"].fillna(0.523), bins=np.linspace(0, 1, 20)).astype(str)
    feature_cols.append("pitcher_success_bin")
    
    num_cols = [c for c in feature_cols if c not in CAT_COLS]
    
    cat_maps, num_medians = fit_custom_preprocessor(df, CAT_COLS, num_cols)
    X_full = transform_custom_preprocessor(df, CAT_COLS, num_cols, cat_maps, num_medians)
    
    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    model_types = ["XGBoost", "LightGBM"]
    oof_preds = {m_type: np.zeros(len(df), dtype=float) for m_type in model_types}
    trained_fold_models = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_full, y_all)):
        print(f"\n[RTX 5060 GPU] Fold {fold + 1} / {n_splits} Start...")
        X_train_f, y_train_f = X_full.iloc[train_idx], y_all[train_idx]
        X_val_f, y_val_f = X_full.iloc[val_idx], y_all[val_idx]
        
        fold_models = {
            "XGBoost": XGBRegressor(
                n_estimators=500, learning_rate=0.03, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                random_state=42 + fold, n_jobs=-1, tree_method="hist", objective="reg:squarederror"
            ),
            "LightGBM": LGBMRegressor(
                n_estimators=500, learning_rate=0.03, max_depth=10, num_leaves=127, subsample=0.8, colsample_bytree=0.8,
                random_state=42 + fold, n_jobs=-1, objective="rmse"
            )
        }
        
        for m_name, model in fold_models.items():
            t0 = time.time()
            if m_name == "LightGBM":
                model.fit(X_train_f, y_train_f, categorical_feature=CAT_COLS)
            else:
                model.fit(X_train_f, y_train_f)
                
            pred_val = clip_prob(model.predict(X_val_f))
            oof_preds[m_name][val_idx] = pred_val
            brier, base_brier, score = calculate_bss(y_val_f, pred_val)
            print(f"  [GPU Fold {fold+1}] {m_name} | BSS: {score:.2f} ({time.time()-t0:.1f}s)")
            
        trained_fold_models.append(fold_models)

    opt_weights = optimize_weights(oof_preds, y_all)
    oof_ensemble = clip_prob(sum(oof_preds[m_name] * w for m_name, w in opt_weights.items()))
    
    calibrator = IsotonicRegression(y_min=1e-5, y_max=1-1e-5, out_of_bounds='clip')
    calibrator.fit(oof_ensemble, y_all)
    calibrated_oof = clip_prob(calibrator.transform(oof_ensemble))
    
    _, _, final_score = calculate_bss(y_all, calibrated_oof)
    print(f"\n[Calibrated Out-Of-Fold BSS Score]: {final_score:.2f}")
    print(f"Completed in {time.time()-t_start:.1f}s")

    os.makedirs(MODEL_DIR, exist_ok=True)
    pipeline_artifact = {
        "cat_maps": cat_maps,
        "num_medians": num_medians,
        "trained_fold_models": trained_fold_models,
        "weights": opt_weights,
        "calibrator": calibrator,
        "feature_cols": feature_cols,
        "cat_cols": CAT_COLS,
        "num_cols": num_cols,
        "trackman_meta_dict": trackman_meta_dict
    }
    joblib.dump(pipeline_artifact, os.path.join(MODEL_DIR, "ensemble_pipeline.pkl"), compress=3)

    # Submission test
    test_raw = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig")
    test_df = engineer_features(test_raw, trackman_meta_dict)
    
    # Add pitcher_success_bin
    test_df["pitcher_success_bin"] = np.digitize(test_df["asof_pitcher_success_rate_smoothed"].fillna(0.523), bins=np.linspace(0, 1, 20)).astype(str)
    
    X_test = transform_custom_preprocessor(test_df, CAT_COLS, num_cols, cat_maps, num_medians)
    
    raw_pred = np.zeros(len(test_df), dtype=float)
    for fold_models in trained_fold_models:
        for m_name, model in fold_models.items():
            w = opt_weights.get(m_name, 0.0)
            if w > 0:
                raw_pred += (clip_prob(model.predict(X_test)) * w) / n_splits
    final_pred = clip_prob(calibrator.transform(raw_pred))
    
    sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    sub[TARGET_COL] = final_pred
    sub.to_csv(os.path.join(SUBMIT_DIR, "submission.csv"), index=False)
    
    with zipfile.ZipFile("submit_gpu_rtx5060.zip", 'w', zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(SUBMIT_DIR):
            for file in files:
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, SUBMIT_DIR)
                z.write(full_p, rel_p)

    print(f"Created submit_gpu_rtx5060.zip successfully!")

if __name__ == "__main__":
    run_rtx5060_gpu_pipeline()
