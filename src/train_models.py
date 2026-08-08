import os
import sys
import time
# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from sklearn.isotonic import IsotonicRegression

# pyrefly: ignore [missing-import]
from catboost import CatBoostRegressor
# pyrefly: ignore [missing-import]
from xgboost import XGBRegressor

# pyrefly: ignore [missing-import]
from lightgbm import LGBMRegressor

from feature_engineering import build_trackman_meta_dict, engineer_features, META_METRIC_COLS

def log_print(*args, **kwargs):
    kwargs['flush'] = True
    print(*args, **kwargs)

DATA_DIR = "./baseline/open/data"
PROCESSED_DIR = "./src/processed"
MODEL_DIR = "./baseline/open/baseline_submit/model"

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

def clip_prob(pred):
    return np.clip(pred, 1e-5, 1 - 1e-5)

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
    
    opt_weights_dict = {name: float(w) for name, w in zip(model_names, best_weights)}
    return opt_weights_dict

def run_pipeline():
    log_print("=== Step 1. Loading & Preparing Features ===")
    trackman_meta_dict, _ = build_trackman_meta_dict(os.path.join(DATA_DIR, "trackman_history.csv"))
    
    log_print("Loading train.csv...")
    train_raw = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig")
    
    log_print("Engineering features...")
    df = engineer_features(train_raw, trackman_meta_dict)
    
    ignore_cols = [ID_COL, TARGET_COL, "season"]
    feature_cols = [c for c in df.columns if c not in ignore_cols]
    num_cols = [c for c in feature_cols if c not in CAT_COLS]
    
    log_print(f"Total features: {len(feature_cols)} (Categorical: {len(CAT_COLS)}, Numerical: {len(num_cols)})")
    
    y_all = df[TARGET_COL].values.astype(float)
    
    log_print("Fitting preprocessor on full data...")
    cat_maps, num_medians = fit_custom_preprocessor(df, CAT_COLS, num_cols)
    X_full = transform_custom_preprocessor(df, CAT_COLS, num_cols, cat_maps, num_medians)
    
    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    model_types = ["CatBoost_Depth8", "CatBoost_Depth6", "XGBoost", "LightGBM"]
    oof_preds = {m_type: np.zeros(len(df), dtype=float) for m_type in model_types}
    
    trained_fold_models = []
    
    log_print(f"\n=== Step 2. Starting 5-Fold K-Fold Cross Validation ({n_splits} Folds) ===")
    t_start = time.time()
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_full, y_all)):
        log_print(f"\n[PROGRESS] ---------------- Fold {fold + 1} / {n_splits} Start ----------------")
        X_train_f, y_train_f = X_full.iloc[train_idx], y_all[train_idx]
        X_val_f, y_val_f = X_full.iloc[val_idx], y_all[val_idx]
        
        fold_models = {}
        
        fold_models["CatBoost_Depth8"] = CatBoostRegressor(
            iterations=350, learning_rate=0.05, depth=8, random_seed=42 + fold, verbose=0, loss_function="RMSE", task_type="CPU"
        )
        fold_models["CatBoost_Depth6"] = CatBoostRegressor(
            iterations=350, learning_rate=0.06, depth=6, random_seed=2024 + fold, verbose=0, loss_function="RMSE", task_type="CPU"
        )
        fold_models["XGBoost"] = XGBRegressor(
            n_estimators=400, learning_rate=0.03, max_depth=8, subsample=0.8, colsample_bytree=0.8,
            random_state=42 + fold, n_jobs=-1, tree_method="hist", device="cpu", objective="reg:squarederror"
        )
        fold_models["LightGBM"] = LGBMRegressor(
            n_estimators=450, learning_rate=0.03, max_depth=10, num_leaves=127, subsample=0.8, colsample_bytree=0.8,
            random_state=42 + fold, n_jobs=-1, objective="rmse"
        )
        
        for m_name, model in fold_models.items():
            t0 = time.time()
            log_print(f"  [Fold {fold+1}] Training {m_name}...")
            if "CatBoost" in m_name:
                model.fit(X_train_f, y_train_f, cat_features=CAT_COLS)
            elif m_name == "LightGBM":
                model.fit(X_train_f, y_train_f, categorical_feature=CAT_COLS)
            else:
                model.fit(X_train_f, y_train_f)
                
            pred_val = clip_prob(model.predict(X_val_f))
            oof_preds[m_name][val_idx] = pred_val
            
            brier, base_brier, score = calculate_bss(y_val_f, pred_val)
            log_print(f"  [Fold {fold+1}] Finished {m_name} | Val Brier: {brier:.6f} | BSS: {score:.2f} ({time.time()-t0:.1f}s)")
            
        trained_fold_models.append(fold_models)
        log_print(f"[PROGRESS] Fold {fold + 1} / {n_splits} Completed!")

    log_print(f"\n=== Step 3. Out-Of-Fold (OOF) Evaluation & Weight Optimization ===")
    for m_name in model_types:
        brier, base_brier, score = calculate_bss(y_all, oof_preds[m_name])
        log_print(f"OOF [{m_name}] BSS Score: {score:.2f}")

    opt_weights = optimize_weights(oof_preds, y_all)
    log_print("\nOptimal Ensemble Weights:", opt_weights)
    
    oof_ensemble = sum(oof_preds[m_name] * w for m_name, w in opt_weights.items())
    oof_ensemble = clip_prob(oof_ensemble)
    
    brier, base_brier, ens_score = calculate_bss(y_all, oof_ensemble)
    log_print(f"[OOF Weighted Ensemble Raw BSS Score]: {ens_score:.2f}")
    
    log_print("\n=== Step 4. Fitting Isotonic Regression Calibration ===")
    calibrator = IsotonicRegression(y_min=1e-5, y_max=1-1e-5, out_of_bounds='clip')
    calibrator.fit(oof_ensemble, y_all)
    
    calibrated_oof = calibrator.transform(oof_ensemble)
    calibrated_oof = clip_prob(calibrated_oof)
    
    brier, base_brier, cal_score = calculate_bss(y_all, calibrated_oof)
    log_print(f"[Calibrated Out-Of-Fold BSS Score]: {cal_score:.2f}")
    log_print(f"Total 5-Fold Training completed in {time.time()-t_start:.1f}s")

    log_print("\n=== Step 5. Saving Full 5-Fold Ensemble Pipeline & Calibrator ===")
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
    
    model_save_path = os.path.join(MODEL_DIR, "ensemble_pipeline.pkl")
    joblib.dump(pipeline_artifact, model_save_path, compress=3)
    log_print(f"Saved 5-Fold Ensemble Pipeline artifact to {model_save_path}")

if __name__ == "__main__":
    run_pipeline()
