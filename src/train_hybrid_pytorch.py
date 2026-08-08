import os
import sys
import time
import joblib
import zipfile
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from feature_engineering import build_trackman_meta_dict, engineer_features
from pytorch_model import PyTorchRegressorWrapper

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

def run_hybrid_training():
    print("=== Step 1. Loading Pre-trained GBDT 5-Fold Pipeline ===")
    pipeline_path = os.path.join(MODEL_DIR, "ensemble_pipeline.pkl")
    if not os.path.exists(pipeline_path):
        print(f"Error: {pipeline_path} not found. Run train_models.py first!")
        return

    pipeline = joblib.load(pipeline_path)
    cat_maps = pipeline["cat_maps"]
    num_medians = pipeline["num_medians"]
    cat_cols = pipeline["cat_cols"]
    num_cols = pipeline["num_cols"]
    trained_fold_models = pipeline["trained_fold_models"]
    gbdt_weights = pipeline["weights"]
    trackman_meta_dict = pipeline["trackman_meta_dict"]

    print("Loading train.csv...")
    train_raw = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig")
    df = engineer_features(train_raw, trackman_meta_dict)
    y_all = df[TARGET_COL].values.astype(float)
    X_full = transform_custom_preprocessor(df, cat_cols, num_cols, cat_maps, num_medians)

    print("\n=== Step 2. Predicting GBDT Ensemble Out-Of-Fold ===")
    n_folds = len(trained_fold_models)
    gbdt_pred = np.zeros(len(df), dtype=float)
    total_w = sum(gbdt_weights.values())

    for fold_models in trained_fold_models:
        for m_name, model in fold_models.items():
            w = gbdt_weights.get(m_name, 0.0)
            if w > 0:
                pred_m = clip_prob(model.predict(X_full))
                gbdt_pred += (pred_m * w) / n_folds

    if total_w > 0:
        gbdt_pred = gbdt_pred / total_w
    gbdt_pred = clip_prob(gbdt_pred)

    brier, base_brier, gbdt_score = calculate_bss(y_all, gbdt_pred)
    print(f"GBDT Ensemble Raw BSS Score: {gbdt_score:.2f}")

    print("\n=== Step 3. Training PyTorch Entity-Embedding Tabular Neural Network ===")
    pytorch_wrapper = PyTorchRegressorWrapper(
        cat_cols=cat_cols,
        num_cols=num_cols,
        epochs=5,
        batch_size=4096,
        lr=2e-3
    )
    pytorch_wrapper.fit(X_full, y_all)
    pytorch_pred = clip_prob(pytorch_wrapper.predict(X_full))

    brier, base_brier, pytorch_score = calculate_bss(y_all, pytorch_pred)
    print(f"PyTorch Neural Net Raw BSS Score: {pytorch_score:.2f}")

    print("\n=== Step 4. Blending GBDT + PyTorch Hybrid Predictions ===")
    # 90% GBDT + 10% PyTorch
    w_gbdt = 0.90
    w_pt = 0.10
    hybrid_raw = w_gbdt * gbdt_pred + w_pt * pytorch_pred
    hybrid_raw = clip_prob(hybrid_raw)

    brier, base_brier, hybrid_raw_score = calculate_bss(y_all, hybrid_raw)
    print(f"Hybrid Raw Blend BSS Score: {hybrid_raw_score:.2f}")

    print("\n=== Step 5. Fitting Isotonic Probability Calibration on Hybrid Model ===")
    hybrid_calibrator = IsotonicRegression(y_min=1e-5, y_max=1-1e-5, out_of_bounds='clip')
    hybrid_calibrator.fit(hybrid_raw, y_all)
    hybrid_calibrated = hybrid_calibrator.transform(hybrid_raw)
    hybrid_calibrated = clip_prob(hybrid_calibrated)

    brier, base_brier, hybrid_cal_score = calculate_bss(y_all, hybrid_calibrated)
    print(f"[Calibrated Hybrid GBDT + PyTorch BSS Score]: {hybrid_cal_score:.2f}")

    print("\n=== Step 6. Saving PyTorch Hybrid Model Artifacts ===")
    torch_model_path = os.path.join(MODEL_DIR, "pytorch_tabular_model.pt")
    torch.save(pytorch_wrapper.model.state_dict(), torch_model_path)
    
    hybrid_pipeline_artifact = {
        "cat_maps": cat_maps,
        "num_medians": num_medians,
        "trained_fold_models": trained_fold_models,
        "weights": gbdt_weights,
        "pytorch_state_dict": pytorch_wrapper.model.state_dict(),
        "cat_cardinalities": [int(X_full[c].max()) + 1 for c in cat_cols],
        "emb_dims": [min(32, max(4, (int(X_full[c].max()) + 1 + 1) // 2)) for c in cat_cols],
        "num_features": len(num_cols),
        "w_gbdt": w_gbdt,
        "w_pt": w_pt,
        "calibrator": hybrid_calibrator,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "trackman_meta_dict": trackman_meta_dict
    }

    hybrid_save_path = os.path.join(MODEL_DIR, "hybrid_pipeline.pkl")
    joblib.dump(hybrid_pipeline_artifact, hybrid_save_path, compress=3)
    print(f"Saved Hybrid Pipeline artifact to {hybrid_save_path}")

    print("\n=== Step 7. Generating Hybrid Submission on test.csv ===")
    test_raw = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig")
    test_df = engineer_features(test_raw, trackman_meta_dict)
    X_test = transform_custom_preprocessor(test_df, cat_cols, num_cols, cat_maps, num_medians)

    print("Predicting test GBDT...")
    test_gbdt = np.zeros(len(test_df), dtype=float)
    for fold_models in trained_fold_models:
        for m_name, model in fold_models.items():
            w = gbdt_weights.get(m_name, 0.0)
            if w > 0:
                pred_m = clip_prob(model.predict(X_test))
                test_gbdt += (pred_m * w) / n_folds
    if total_w > 0:
        test_gbdt = test_gbdt / total_w
    test_gbdt = clip_prob(test_gbdt)

    print("Predicting test PyTorch...")
    test_pt = clip_prob(pytorch_wrapper.predict(X_test))

    print("Blending & Calibrating Hybrid Predictions...")
    test_hybrid_raw = clip_prob(w_gbdt * test_gbdt + w_pt * test_pt)
    test_final = hybrid_calibrator.transform(test_hybrid_raw)
    test_final = clip_prob(test_final)

    sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    sub[TARGET_COL] = test_final
    sub_path = os.path.join(SUBMIT_DIR, "submission_hybrid.csv")
    sub.to_csv(sub_path, index=False)
    print(f"Saved Hybrid submission to {sub_path}")

    print("\n=== Step 8. Creating submit_hybrid_pytorch.zip ===")
    zip_path = "submit_hybrid_pytorch.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(SUBMIT_DIR):
            for file in files:
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, SUBMIT_DIR)
                z.write(full_p, rel_p)

    print(f"🎉 Created {zip_path}! Size: {os.path.getsize(zip_path) / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    run_hybrid_training()
