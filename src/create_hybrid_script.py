import os

SUBMIT_DIR = "./baseline/open/baseline_submit"

SCRIPT_CONTENT = """# script.py
import os
import joblib
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ID_COL = "row_id"
TARGET_COL = "control_success"

HAND_MAP = {"Right": 2, "Left": 1}

META_METRIC_COLS = [
    "tm_rel_speed_mean", "tm_rel_speed_std",
    "tm_spin_rate_mean", "tm_spin_rate_std",
    "tm_induced_vert_break_mean",
    "tm_horz_break_mean",
    "tm_extension_mean",
    "tm_rel_height_mean",
    "tm_rel_side_mean"
]

def clip_prob(pred):
    return np.clip(pred, 1e-5, 1 - 1e-5)

def engineer_features(df, trackman_meta_dict=None):
    df = df.copy()
    df["is_abs_era"] = (df["season"] >= 2024).astype(int)
    
    if trackman_meta_dict is not None:
        meta_arr = np.zeros((len(df), len(META_METRIC_COLS)), dtype=np.float32)
        seasons = df["season"].values.astype(int)
        p_hands = df["pitcher_hand"].map(HAND_MAP).fillna(2).values.astype(int)
        b_hands = df["batter_hand"].map(HAND_MAP).fillna(2).values.astype(int)
        default_vals = [0.0] * len(META_METRIC_COLS)
        for i in range(len(df)):
            k = (seasons[i], p_hands[i], b_hands[i])
            meta_arr[i] = trackman_meta_dict.get(k, default_vals)
        for idx, col in enumerate(META_METRIC_COLS):
            df[col] = meta_arr[:, idx]
            
    df["count_state"] = df["balls_before"].astype(str) + "-" + df["strikes_before"].astype(str)
    df["is_hitter_count"] = ((df["balls_before"] >= 2) & (df["strikes_before"] <= 1)).astype(int)
    df["is_pitcher_count"] = ((df["strikes_before"] == 2) & (df["balls_before"] <= 1)).astype(int)
    df["is_full_count"] = ((df["balls_before"] == 3) & (df["strikes_before"] == 2)).astype(int)
    df["is_two_strike"] = (df["strikes_before"] == 2).astype(int)
    
    df["is_scoring_position"] = ((df["runner_on_2b"] == 1) | (df["runner_on_3b"] == 1)).astype(int)
    df["is_bases_loaded"] = (df["num_runners_on"] == 3).astype(int)
    df["abs_score_diff"] = df["score_diff_pitcher_team"].abs()
    df["is_late_game"] = (df["inning"] >= 7).astype(int)
    df["is_clutch"] = (df["is_late_game"] & (df["abs_score_diff"] <= 2) & (df["li"] > 1.2)).astype(int)
    
    df["pitcher_count_combo"] = df["pitcher_id"].astype(str) + "_" + df["count_state"]
    df["batter_count_combo"] = df["batter_id"].astype(str) + "_" + df["count_state"]
    df["pitcher_batter_combo"] = df["pitcher_id"].astype(str) + "_" + df["batter_id"].astype(str)
    df["same_hand"] = (df["pitcher_hand"] == df["batter_hand"]).astype(int)
    
    C_pitcher, C_batter = 100.0, 50.0
    for col in ["asof_pitcher_success_rate", "asof_pitcher_reverse_rate", "asof_pitcher_middle_rate", "asof_pitcher_ball_rate", "asof_pitcher_strike_rate"]:
        if col in df.columns:
            df[f"{col}_smoothed"] = (df["asof_pitcher_n"] * df[col].fillna(0.523) + C_pitcher * 0.523) / (df["asof_pitcher_n"] + C_pitcher)
    for col in ["asof_batter_success_rate", "asof_batter_middle_rate"]:
        if col in df.columns:
            df[f"{col}_smoothed"] = (df["asof_batter_n"] * df[col].fillna(0.523) + C_batter * 0.523) / (df["asof_batter_n"] + C_batter)
        
    df["diff_prev1_success"] = df["asof_pitcher_prev1_game_success_rate"] - df["asof_pitcher_success_rate_smoothed"]
    df["diff_prev3_success"] = df["asof_pitcher_prev3_game_success_rate"] - df["asof_pitcher_success_rate_smoothed"]
    df["diff_prev5_success"] = df["asof_pitcher_prev5_game_success_rate"] - df["asof_pitcher_success_rate_smoothed"]
    df["pitcher_volatility"] = df["diff_prev1_success"].abs() + df["diff_prev3_success"].abs()
    
    df["strike_to_ball_ratio"] = df["asof_pitcher_strike_rate_smoothed"] / (df["asof_pitcher_ball_rate_smoothed"] + 1e-5)
    df["reverse_to_success_ratio"] = df["asof_pitcher_reverse_rate_smoothed"] / (df["asof_pitcher_success_rate_smoothed"] + 1e-5)
    df["middle_to_success_ratio"] = df["asof_pitcher_middle_rate_smoothed"] / (df["asof_pitcher_success_rate_smoothed"] + 1e-5)
    
    df["pitcher_success_bin"] = np.digitize(df["asof_pitcher_success_rate_smoothed"].fillna(0.523), bins=np.linspace(0, 1, 20)).astype(str)
    
    p_fast = df["asof_pitcher_fastball_rate"].clip(1e-5, 1.0)
    p_break = df["asof_pitcher_breaking_rate"].clip(1e-5, 1.0)
    p_off = df["asof_pitcher_offspeed_rate"].clip(1e-5, 1.0)
    df["pitchmix_entropy"] = - (p_fast * np.log(p_fast) + p_break * np.log(p_break) + p_off * np.log(p_off))
    df["win_expectancy_diff"] = df["home_win_expectancy"] - df["away_win_expectancy"]
    df["li_log"] = np.log1p(df["li"].clip(lower=0))
    return df

def transform_preprocessor(df, cat_cols, num_cols, cat_maps, num_medians):
    out_dict = {}
    for c in cat_cols:
        mapping = cat_maps[c]
        vals = df[c].astype(str).values
        out_dict[c] = np.array([mapping.get(v, -1) for v in vals], dtype=int)
    for c in num_cols:
        vals = df[c].values.astype(np.float32)
        out_dict[c] = np.where(np.isnan(vals), num_medians[c], vals)
    return pd.DataFrame(out_dict)

class TabularDataset(Dataset):
    def __init__(self, X_cat, X_num):
        self.X_cat = torch.tensor(X_cat, dtype=torch.long)
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
    def __len__(self): return len(self.X_cat)
    def __getitem__(self, idx): return self.X_cat[idx], self.X_num[idx]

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

def resolve_file(given, candidates):
    if given and os.path.exists(given): return os.path.abspath(given)
    for c in candidates:
        if os.path.exists(c): return os.path.abspath(c)
    return given

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=str, default="../data/test.csv")
    parser.add_argument("--sample_submission", type=str, default="../data/sample_submission.csv")
    parser.add_argument("--model_dir", type=str, default="./model")
    parser.add_argument("--output", type=str, default="./output/submission.csv")
    args, _ = parser.parse_known_args()

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    TEST_PATH = resolve_file(args.test, [os.path.join(BASE_DIR, "..", "data", "test.csv")])
    SUB_PATH = resolve_file(args.sample_submission, [os.path.join(BASE_DIR, "..", "data", "sample_submission.csv")])
    MODEL_DIR = resolve_file(args.model_dir, [os.path.join(BASE_DIR, "model")])
    MODEL_PATH = os.path.join(MODEL_DIR, "clean_hybrid_pipeline.pkl")
    OUT_PATH = os.path.abspath(args.output)
    
    print(f"Loading pipeline from {MODEL_PATH}...")
    
    import __main__
    setattr(__main__, "PyTorchTabularResNet", PyTorchTabularResNet)
    
    pipeline = joblib.load(MODEL_PATH)
    
    test_raw = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
    sub = pd.read_csv(SUB_PATH, encoding="utf-8-sig")
    
    df = engineer_features(test_raw, pipeline["trackman_meta_dict"])
    X_test = transform_preprocessor(df, pipeline["cat_cols"], pipeline["num_cols"], pipeline["cat_maps"], pipeline["num_medians"])
    
    print("Inference GBDT...")
    test_gbdt = np.zeros(len(df), dtype=float)
    n_splits = len(pipeline["trained_gbdt_models"])
    for fold_models in pipeline["trained_gbdt_models"]:
        for m_name, model in fold_models.items():
            w = pipeline["gbdt_weights"].get(m_name, 0.0)
            if w > 0:
                test_gbdt += (clip_prob(model.predict(X_test)) * w) / n_splits
    test_gbdt = clip_prob(test_gbdt / sum(pipeline["gbdt_weights"].values()))
    
    print("Inference PyTorch...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_pt = np.zeros(len(df), dtype=float)
    ds = TabularDataset(X_test[pipeline["cat_cols"]].values.astype(np.int64), X_test[pipeline["num_cols"]].values.astype(np.float32))
    loader = DataLoader(ds, batch_size=8192, shuffle=False)
    
    for pt_model in pipeline["pytorch_fold_models"]:
        pt_model = pt_model.to(device)
        pt_model.eval()
        preds_list = []
        with torch.no_grad():
            for xc, xn in loader:
                # Always apply sigmoid as our new model output is logits
                preds = torch.sigmoid(pt_model(xc.to(device), xn.to(device))).cpu().numpy().flatten()
                preds_list.append(preds)
        test_pt += np.concatenate(preds_list) / n_splits
    test_pt = clip_prob(test_pt)
    
    print("Ensembling & Platt Scaling...")
    test_hybrid = clip_prob(pipeline["w_gbdt"] * test_gbdt + pipeline["w_pt"] * test_pt)
    
    if type(pipeline["calibrator"]).__name__ == "LogisticRegression":
        epsilon = 1e-5
        test_logit = np.log((test_hybrid + epsilon) / (1 - test_hybrid + epsilon)).reshape(-1, 1)
        test_final = pipeline["calibrator"].predict_proba(test_logit)[:, 1]
    else:
        test_final = pipeline["calibrator"].transform(test_hybrid)
        
    test_final = clip_prob(test_final)
    
    sub[TARGET_COL] = test_final
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    sub.to_csv(OUT_PATH, index=False)
    print(f"Saved to {OUT_PATH}")

if __name__ == "__main__":
    main()
"""

REQUIREMENTS_CONTENT = """catboost
xgboost
lightgbm
scikit-learn
pandas
numpy
joblib
torch
"""

if __name__ == "__main__":
    os.makedirs(SUBMIT_DIR, exist_ok=True)
    
    with open(os.path.join(SUBMIT_DIR, "script.py"), "w", encoding="utf-8") as f:
        f.write(SCRIPT_CONTENT)
        
    with open(os.path.join(SUBMIT_DIR, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write(REQUIREMENTS_CONTENT)
        
    print("Successfully updated script.py and requirements.txt in SUBMIT_DIR")
