"""
CatBoost (Depth8 + Depth6) + Google TabNet 5-Fold Hybrid
- CatBoost 5-Fold predictions 추출 (ensemble_pipeline.pkl에서)
- Google TabNet 30 Epoch 5-Fold 학습
- 85% CatBoost + 15% TabNet 블렌딩
- Isotonic Probability Calibration
- submit_catboost_tabnet.zip 생성
"""

import os
import sys
import time
import joblib
import shutil
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.isotonic import IsotonicRegression

import torch
from pytorch_tabnet.tab_model import TabNetRegressor

from feature_engineering import build_trackman_meta_dict, engineer_features

def print(*args, **kwargs):
    kwargs['flush'] = True
    import builtins
    builtins.print(*args, **kwargs)

DATA_DIR = "./baseline/open/data"
MODEL_DIR = "./baseline/open/baseline_submit/model"
SUBMIT_DIR = "./baseline/open/baseline_submit"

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

def run_catboost_tabnet_pipeline():
    print("=== Step 1. Loading Ensemble Pipeline & Data ===")
    pipeline_path = os.path.join(MODEL_DIR, "ensemble_pipeline.pkl")
    if not os.path.exists(pipeline_path):
        print(f"Error: {pipeline_path} not found!")
        return

    pipeline = joblib.load(pipeline_path)
    cat_maps     = pipeline["cat_maps"]
    num_medians  = pipeline["num_medians"]
    trained_fold_models = pipeline["trained_fold_models"]
    feature_cols = pipeline["feature_cols"]
    cat_cols     = pipeline["cat_cols"]
    num_cols     = pipeline["num_cols"]
    trackman_meta_dict = pipeline["trackman_meta_dict"]

    print("Loading train.csv ...")
    train_raw = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig")
    df = engineer_features(train_raw, trackman_meta_dict)
    X_full = transform_custom_preprocessor(df, cat_cols, num_cols, cat_maps, num_medians)
    y_all = df[TARGET_COL].values.astype(np.float32)

    # TabNet 입력: CatBoost 피처만 사용 (feature_cols)
    X_arr = X_full[feature_cols].values.astype(np.float32)

    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    print("\n=== Step 2. Extracting CatBoost-Only 5-Fold OOF Predictions ===")
    # CatBoost_Depth8 + CatBoost_Depth6 두 모델만 사용 (50:50)
    cat_oof_pred = np.zeros(len(df), dtype=float)

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_arr, y_all)):
        fold_models = trained_fold_models[fold_idx]
        X_val_f = X_full  # full DataFrame for CatBoost Pool
        X_val_fold = X_full.iloc[val_idx]

        fold_cat_pred = np.zeros(len(val_idx), dtype=float)
        cat_weight_total = 0.0
        for m_name in ["CatBoost_Depth8", "CatBoost_Depth6"]:
            if m_name in fold_models:
                pred = clip_prob(fold_models[m_name].predict(X_val_fold))
                fold_cat_pred += pred
                cat_weight_total += 1.0

        if cat_weight_total > 0:
            fold_cat_pred /= cat_weight_total
        cat_oof_pred[val_idx] = clip_prob(fold_cat_pred)

    _, _, cat_oof_score = calculate_bss(y_all, cat_oof_pred)
    print(f"CatBoost-Only 5-Fold OOF BSS Score: {cat_oof_score:.2f}")

    print("\n=== Step 3. Training Google TabNet 5-Fold (30 Epochs) ===")
    # TabNet 카테고리 정보 설정
    cat_idxs = [feature_cols.index(c) for c in cat_cols if c in feature_cols]
    cat_dims = []
    for c in cat_cols:
        if c in feature_cols:
            unique_count = int(X_full[c].max()) + 2
            cat_dims.append(unique_count)
    cat_emb_dims = [max(1, min(50, (dim + 1) // 2)) for dim in cat_dims]

    tabnet_oof_pred = np.zeros(len(df), dtype=float)
    tabnet_fold_models = []
    t_start = time.time()

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_arr, y_all)):
        t0 = time.time()
        print(f"[Google TabNet 5-Fold] Training Fold {fold+1} / {n_splits}...")
        X_tr, y_tr = X_arr[train_idx], y_all[train_idx].reshape(-1, 1)
        X_va, y_va = X_arr[val_idx], y_all[val_idx].reshape(-1, 1)

        tabnet = TabNetRegressor(
            n_d=32, n_a=32, n_steps=4, gamma=1.3,
            cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=cat_emb_dims,
            n_independent=2, n_shared=2, lambda_sparse=1e-4,
            optimizer_fn=torch.optim.Adam,
            optimizer_params=dict(lr=2e-2),
            scheduler_params=dict(step_size=10, gamma=0.8),
            scheduler_fn=torch.optim.lr_scheduler.StepLR,
            mask_type='entmax',
            verbose=0
        )

        tabnet.fit(
            X_train=X_tr, y_train=y_tr,
            eval_set=[(X_va, y_va)],
            eval_name=['val'],
            eval_metric=['rmse'],
            max_epochs=30,
            patience=6,
            batch_size=65536,
            virtual_batch_size=4096,
            num_workers=0,
            drop_last=False
        )

        val_preds = clip_prob(tabnet.predict(X_va).flatten())
        tabnet_oof_pred[val_idx] = val_preds

        _, _, tn_fold_score = calculate_bss(y_all[val_idx], val_preds)
        print(f"  [TabNet Fold {fold+1}] Val BSS: {tn_fold_score:.2f} ({time.time()-t0:.1f}s)")
        tabnet_fold_models.append(tabnet)

    _, _, tabnet_oof_score = calculate_bss(y_all, tabnet_oof_pred)
    print(f"\n[Clean 5-Fold Google TabNet OOF BSS Score]: {tabnet_oof_score:.2f} (Total: {time.time()-t_start:.1f}s)")

    print("\n=== Step 4. Hybrid Blend (85% CatBoost + 15% Google TabNet) ===")
    w_cat = 0.85
    w_tn  = 0.15
    hybrid_oof = clip_prob(w_cat * cat_oof_pred + w_tn * tabnet_oof_pred)
    _, _, hybrid_raw_score = calculate_bss(y_all, hybrid_oof)
    print(f"Hybrid Raw OOF BSS Score: {hybrid_raw_score:.2f}")

    print("\n=== Step 5. Isotonic Probability Calibration ===")
    calibrator = IsotonicRegression(y_min=1e-5, y_max=1-1e-5, out_of_bounds='clip')
    calibrator.fit(hybrid_oof, y_all)
    calibrated_oof = clip_prob(calibrator.transform(hybrid_oof))
    _, _, final_score = calculate_bss(y_all, calibrated_oof)
    print(f"[BEST] CatBoost + TabNet Hybrid Calibrated OOF BSS: {final_score:.2f}")

    print("\n=== Step 6. Saving CatBoost+TabNet Hybrid Artifacts ===")
    tabnet_dir = os.path.join(MODEL_DIR, "catboost_tabnet_folds")
    os.makedirs(tabnet_dir, exist_ok=True)
    for idx, model in enumerate(tabnet_fold_models):
        model.save_model(os.path.join(tabnet_dir, f"tabnet_fold_{idx}"))

    artifact = {
        "cat_maps": cat_maps,
        "num_medians": num_medians,
        "trained_fold_models": trained_fold_models,
        "tabnet_fold_models": tabnet_fold_models,
        "w_cat": w_cat,
        "w_tn": w_tn,
        "calibrator": calibrator,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "feature_cols": feature_cols,
        "trackman_meta_dict": trackman_meta_dict,
        "cat_idxs": cat_idxs,
        "cat_dims": cat_dims,
        "cat_emb_dims": cat_emb_dims,
        "oof_bss": final_score,
    }
    artifact_path = os.path.join(MODEL_DIR, "catboost_tabnet_pipeline.pkl")
    joblib.dump(artifact, artifact_path, compress=3)
    print(f"Saved artifact to {artifact_path}")

    print("\n=== Step 7. Inference on test.csv ===")
    test_raw = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig")
    test_df = engineer_features(test_raw, trackman_meta_dict)
    X_test_full = transform_custom_preprocessor(test_df, cat_cols, num_cols, cat_maps, num_medians)
    X_test_arr = X_test_full[feature_cols].values.astype(np.float32)

    # CatBoost 평균 예측
    test_cat = np.zeros(len(test_df), dtype=float)
    n_models = 0
    for fold_models in trained_fold_models:
        for m_name in ["CatBoost_Depth8", "CatBoost_Depth6"]:
            if m_name in fold_models:
                test_cat += clip_prob(fold_models[m_name].predict(X_test_full))
                n_models += 1
    if n_models > 0:
        test_cat /= n_models
    test_cat = clip_prob(test_cat)

    # TabNet 평균 예측
    test_tn = np.zeros(len(test_df), dtype=float)
    for tn_model in tabnet_fold_models:
        test_tn += clip_prob(tn_model.predict(X_test_arr).flatten()) / n_splits
    test_tn = clip_prob(test_tn)

    # 블렌딩 + 보정
    test_hybrid = clip_prob(w_cat * test_cat + w_tn * test_tn)
    test_final  = clip_prob(calibrator.transform(test_hybrid))

    sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    sub[TARGET_COL] = test_final
    sub_path = os.path.join(SUBMIT_DIR, "submission_catboost_tabnet.csv")
    sub.to_csv(sub_path, index=False)
    print(f"Saved submission to {sub_path}")

    print("\n=== Step 8. Creating submit_catboost_tabnet.zip ===")
    zip_path = os.path.join("SUBMIT_ZIPS", "submit_catboost_tabnet.zip")
    os.makedirs("SUBMIT_ZIPS", exist_ok=True)
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(SUBMIT_DIR):
            if 'output' in root or '__pycache__' in root:
                continue
            for file in files:
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, SUBMIT_DIR)
                z.write(full_p, rel_p)

    print(f"Created {zip_path}! Size: {os.path.getsize(zip_path) / 1024 / 1024:.2f} MB")
    print(f"\n[FINAL] CatBoost + TabNet Hybrid OOF BSS: {final_score:.2f}")
    print(f"  - CatBoost OOF BSS: {cat_oof_score:.2f}")
    print(f"  - TabNet OOF BSS:   {tabnet_oof_score:.2f}")
    print(f"  - Hybrid (85/15):   {final_score:.2f}")

if __name__ == "__main__":
    run_catboost_tabnet_pipeline()
