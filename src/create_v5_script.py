import os

OUT_SCRIPT_PATH = "./baseline/open/baseline_submit/script.py"

V5_SCRIPT_CONTENT = """# script.py
import os
import joblib
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import xgboost as xgb
import lightgbm as lgb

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

def engineer_features_v5(df, trackman_meta_dict=None, pitcher_cluster_dict=None, zscore_stats=None, te_dicts=None):
    df = df.copy()
    df["is_abs_era"] = (df["season"] >= 2024).astype(int)
    
    df["H2H_matchup"] = df["pitcher_id"].astype(str) + "_" + df["batter_id"].astype(str)
    
    if te_dicts is not None:
        global_mean = 0.523
        for col in ["pitcher_id", "batter_id", "pitcher_team_id", "batter_team_id", "H2H_matchup"]:
            df[f"{col}_te"] = df[col].map(te_dicts.get(col, {})).fillna(global_mean)
            
    df["stadium_owner_team"] = np.where(df["top_bottom"] == 1, df["batter_team_id"], df["pitcher_team_id"])
    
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
            
    if pitcher_cluster_dict is not None:
        df["pitcher_style_cluster"] = df["pitcher_id"].map(pitcher_cluster_dict).fillna(-1).astype(int)
    else:
        df["pitcher_style_cluster"] = -1
    
    df["count_state"] = df["balls_before"].astype(str) + "-" + df["strikes_before"].astype(str)
    df["is_hitter_count"] = ((df["balls_before"] >= 2) & (df["strikes_before"] <= 1)).astype(int)
    df["is_pitcher_count"] = ((df["strikes_before"] == 2) & (df["balls_before"] <= 1)).astype(int)
    df["is_full_count"] = ((df["balls_before"] == 3) & (df["strikes_before"] == 2)).astype(int)
    df["is_two_strike"] = (df["strikes_before"] == 2).astype(int)
    
    df["count_leverage"] = df["balls_before"] - df["strikes_before"]
    
    df["is_scoring_position"] = ((df["runner_on_2b"] == 1) | (df["runner_on_3b"] == 1)).astype(int)
    df["is_bases_loaded"] = (df["num_runners_on"] == 3).astype(int)
    df["abs_score_diff"] = df["score_diff_pitcher_team"].abs()
    df["is_late_game"] = (df["inning"] >= 7).astype(int)
    df["is_clutch"] = (df["is_late_game"] & (df["abs_score_diff"] <= 2) & (df["li"] > 1.2)).astype(int)
    
    df["pitcher_count_combo"] = df["pitcher_id"].astype(str) + "_" + df["count_state"]
    df["batter_count_combo"] = df["batter_id"].astype(str) + "_" + df["count_state"]
    df["same_hand"] = (df["pitcher_hand"] == df["batter_hand"]).astype(int)
    
    C_pitcher, C_batter = 100.0, 50.0
    global_mean = 0.523
    
    pitcher_rate_cols = [
        "asof_pitcher_success_rate", "asof_pitcher_reverse_rate", "asof_pitcher_middle_rate",
        "asof_pitcher_ball_rate", "asof_pitcher_strike_rate"
    ]
    for c in pitcher_rate_cols:
        if c in df.columns:
            smoothed_col = f"{c}_smoothed"
            df[smoothed_col] = (df["asof_pitcher_n"] * df[c].fillna(global_mean) + C_pitcher * global_mean) / (df["asof_pitcher_n"] + C_pitcher)
            
            if zscore_stats is not None and (df["season"] == 2025).any():
                mean_2024 = zscore_stats.get(f"{c}_smoothed_mean", 0.0)
                std_2024 = zscore_stats.get(f"{c}_smoothed_std", 1.0)
                df[f"{c}_zscore"] = np.where(
                    df["season"] == 2025,
                    (df[smoothed_col] - mean_2024) / (std_2024 + 1e-5),
                    df.groupby("season")[smoothed_col].transform(lambda x: (x - x.mean()) / (x.std() + 1e-5))
                )
            else:
                df[f"{c}_zscore"] = df.groupby("season")[smoothed_col].transform(lambda x: (x - x.mean()) / (x.std() + 1e-5))
        
    batter_rate_cols = ["asof_batter_success_rate", "asof_batter_middle_rate"]
    for c in batter_rate_cols:
        if c in df.columns:
            smoothed_col = f"{c}_smoothed"
            df[smoothed_col] = (df["asof_batter_n"] * df[c].fillna(global_mean) + C_batter * global_mean) / (df["asof_batter_n"] + C_batter)
            if zscore_stats is not None and (df["season"] == 2025).any():
                mean_2024 = zscore_stats.get(f"{c}_smoothed_mean", 0.0)
                std_2024 = zscore_stats.get(f"{c}_smoothed_std", 1.0)
                df[f"{c}_zscore"] = np.where(
                    df["season"] == 2025,
                    (df[smoothed_col] - mean_2024) / (std_2024 + 1e-5),
                    df.groupby("season")[smoothed_col].transform(lambda x: (x - x.mean()) / (x.std() + 1e-5))
                )
            else:
                df[f"{c}_zscore"] = df.groupby("season")[smoothed_col].transform(lambda x: (x - x.mean()) / (x.std() + 1e-5))

    df["diff_prev1_success"] = df["asof_pitcher_prev1_game_success_rate"] - df["asof_pitcher_success_rate_smoothed"]
    df["diff_prev3_success"] = df["asof_pitcher_prev3_game_success_rate"] - df["asof_pitcher_success_rate_smoothed"]
    df["diff_prev5_success"] = df["asof_pitcher_prev5_game_success_rate"] - df["asof_pitcher_success_rate_smoothed"]
    
    df["diff_prev1_middle"] = df["asof_pitcher_prev1_game_middle_rate"] - df["asof_pitcher_middle_rate_smoothed"]
    df["diff_prev3_middle"] = df["asof_pitcher_prev3_game_middle_rate"] - df["asof_pitcher_middle_rate_smoothed"]
    df["diff_prev5_middle"] = df["asof_pitcher_prev5_game_middle_rate"] - df["asof_pitcher_middle_rate_smoothed"]
    
    df["pitcher_volatility"] = df["diff_prev1_success"].abs() + df["diff_prev3_success"].abs()
    df["li_log"] = np.log1p(df["li"].clip(lower=0))
    df["pressure_interaction"] = df["pitcher_volatility"] * df["li_log"]
    
    df["strike_to_ball_ratio"] = df["asof_pitcher_strike_rate_smoothed"] / (df["asof_pitcher_ball_rate_smoothed"] + 1e-5)
    df["reverse_to_success_ratio"] = df["asof_pitcher_reverse_rate_smoothed"] / (df["asof_pitcher_success_rate_smoothed"] + 1e-5)
    df["middle_to_success_ratio"] = df["asof_pitcher_middle_rate_smoothed"] / (df["asof_pitcher_success_rate_smoothed"] + 1e-5)
    
    p_fast = df["asof_pitcher_fastball_rate"].clip(1e-5, 1.0)
    p_break = df["asof_pitcher_breaking_rate"].clip(1e-5, 1.0)
    p_off = df["asof_pitcher_offspeed_rate"].clip(1e-5, 1.0)
    df["pitchmix_entropy"] = - (p_fast * np.log(p_fast) + p_break * np.log(p_break) + p_off * np.log(p_off))
    
    df["win_expectancy_diff"] = df["home_win_expectancy"] - df["away_win_expectancy"]
    
    return df

def transform_preprocessor(df, cat_cols, num_cols, cat_maps, num_medians):
    out_dict = {}
    for c in cat_cols:
        mapping = cat_maps[c]
        vals = df[c].astype(str).values
        out_dict[c] = np.array([mapping.get(v, -1) for v in vals], dtype=int)
    for c in num_cols:
        vals = df[c].values.astype(np.float32)
        out_dict[c] = np.where(np.isnan(vals), num_medians.get(c, 0.0), vals)
    return pd.DataFrame(out_dict)

class TabularDataset(Dataset):
    def __init__(self, X_cat, X_num):
        self.X_cat = torch.tensor(X_cat, dtype=torch.long)
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
    def __len__(self): return len(self.X_cat)
    def __getitem__(self, idx): return self.X_cat[idx], self.X_num[idx]

class TabularTransformer(nn.Module):
    def __init__(self, cat_cardinalities, num_features, d_model=32, nhead=4, num_layers=2):
        super().__init__()
        self.cat_embeddings = nn.ModuleList([nn.Embedding(max(c+3, 4), d_model) for c in cat_cardinalities])
        
        self.num_weights = nn.Parameter(torch.randn(num_features, d_model) * 0.02)
        self.num_bias = nn.Parameter(torch.randn(num_features, d_model) * 0.02)
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, dropout=0.2, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
    def forward(self, x_cat, x_num):
        batch_size = x_cat.size(0)
        
        cat_embs = [emb(torch.clamp(x_cat[:, i]+1, 0, emb.num_embeddings-1)).unsqueeze(1) for i, emb in enumerate(self.cat_embeddings)]
        if len(cat_embs) > 0:
            cat_embs = torch.cat(cat_embs, dim=1)
        else:
            cat_embs = torch.empty(batch_size, 0, self.cls_token.size(-1), device=x_cat.device)
            
        num_embs = x_num.unsqueeze(-1) * self.num_weights.unsqueeze(0) + self.num_bias.unsqueeze(0)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        
        x = torch.cat([cls_tokens, cat_embs, num_embs], dim=1) 
        x = self.transformer(x)
        return self.head(x[:, 0, :])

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
    
    test_candidates = [
        args.test,
        os.path.join(BASE_DIR, "data", "test.csv"),
        os.path.join(BASE_DIR, "..", "data", "test.csv"),
        "./data/test.csv",
        "../data/test.csv",
        "/app/data/test.csv",
        "/data/test.csv",
        "./test.csv"
    ]
    sub_candidates = [
        args.sample_submission,
        os.path.join(BASE_DIR, "data", "sample_submission.csv"),
        os.path.join(BASE_DIR, "..", "data", "sample_submission.csv"),
        "./data/sample_submission.csv",
        "../data/sample_submission.csv",
        "/app/data/sample_submission.csv",
        "/data/sample_submission.csv",
        "./sample_submission.csv"
    ]
    model_candidates = [
        args.model_dir,
        os.path.join(BASE_DIR, "model"),
        "./model"
    ]
    
    TEST_PATH = resolve_file(args.test, test_candidates)
    SUB_PATH = resolve_file(args.sample_submission, sub_candidates)
    MODEL_DIR = resolve_file(args.model_dir, model_candidates)
    
    MODEL_PATH = os.path.join(MODEL_DIR, "v5_pipeline.pkl")
    OUT_PATH = os.path.abspath(args.output)
    
    print(f"Loading V5 pipeline from {MODEL_PATH}...")
    
    import __main__
    setattr(__main__, "TabularTransformer", TabularTransformer)
    
    pipeline = joblib.load(MODEL_PATH)
    
    test_raw = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
    sub = pd.read_csv(SUB_PATH, encoding="utf-8-sig")
    
    df = engineer_features_v5(test_raw, pipeline["trackman_meta_dict"], pipeline["pitcher_cluster_dict"], pipeline["zscore_stats"], pipeline["te_dicts"])
    X_test = transform_preprocessor(df, pipeline["cat_cols"], pipeline["num_cols"], pipeline["cat_maps"], pipeline["num_medians"])
    
    print("Inference XGBoost & LightGBM...")
    dtest_xgb = xgb.DMatrix(X_test[pipeline["cat_cols"] + pipeline["num_cols"]])
    test_xgb = clip_prob(pipeline["model_xgb"].predict(dtest_xgb))
    test_lgb = clip_prob(pipeline["model_lgb"].predict(X_test[pipeline["cat_cols"] + pipeline["num_cols"]]))
    
    test_gbdt = (test_xgb + test_lgb) / 2.0
    
    print("Inference PyTorch FT-Transformer...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    pt_model = TabularTransformer(pipeline["cat_cardinalities"], len(pipeline["num_cols"]), d_model=32, nhead=4, num_layers=2).to(device)
    pt_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "pytorch_folds", "pytorch_v5.pt"), map_location=device))
    pt_model.eval()
    
    X_cat_t = X_test[pipeline["cat_cols"]].values.astype(np.int64)
    X_num_t = X_test[pipeline["num_cols"]].values.astype(np.float32)
    test_ds = TabularDataset(X_cat_t, X_num_t)
    test_loader = DataLoader(test_ds, batch_size=8192, shuffle=False)
    
    pt_preds_list = []
    with torch.no_grad():
        for x_cat_b, x_num_b in test_loader:
            x_cat_b = x_cat_b.to(device)
            x_num_b = x_num_b.to(device)
            preds = torch.sigmoid(pt_model(x_cat_b, x_num_b)).cpu().numpy().flatten()
            pt_preds_list.append(preds)
            
    test_pt = clip_prob(np.concatenate(pt_preds_list))
    
    print("Ensembling V5...")
    test_final = clip_prob(pipeline["w_gbdt"] * test_gbdt + pipeline["w_pt"] * test_pt)
    
    sub[TARGET_COL] = test_final
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    sub.to_csv(OUT_PATH, index=False)
    
    sub.to_csv("./submission.csv", index=False)
    print(f"Saved to {OUT_PATH} and ./submission.csv")

if __name__ == "__main__":
    main()
"""

def create_script():
    with open(OUT_SCRIPT_PATH, "w", encoding="utf-8") as f:
        f.write(V5_SCRIPT_CONTENT)
    print(f"Successfully created V5 script at {OUT_SCRIPT_PATH}")

if __name__ == "__main__":
    create_script()
