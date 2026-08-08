import os
import zipfile
import shutil

SUBMIT_ZIPS_DIR = "./SUBMIT_ZIPS"
MODEL_PKL = "./baseline/open/baseline_submit/model/ensemble_pipeline.pkl"
OUTPUT_ZIP = os.path.join(SUBMIT_ZIPS_DIR, "submit_2248_fixed.zip")
FINAL_SUBMIT_ZIP = os.path.join(SUBMIT_ZIPS_DIR, "submit_final.zip")
ROOT_SUBMIT = "./submit.zip"

SCRIPT_CONTENT = """# script.py
import os
import joblib
import pandas as pd
import numpy as np

ID_COL = "row_id"
TARGET_COL = "control_success"

def load_test(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    if ID_COL not in df.columns:
        raise ValueError(f"test 데이터에 {ID_COL} 컬럼이 없음: {list(df.columns)[:5]}")
    return df

def load_sample_submission(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    if list(df.columns[:2]) != [ID_COL, TARGET_COL]:
        raise ValueError(f"sample_submission 컬럼 오탈자: {list(df.columns)}")
    return df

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
    
    C_pitcher = 100.0
    C_batter = 50.0
    
    pitcher_rate_cols = [
        "asof_pitcher_success_rate", "asof_pitcher_reverse_rate", "asof_pitcher_middle_rate",
        "asof_pitcher_ball_rate", "asof_pitcher_strike_rate"
    ]
    for c in pitcher_rate_cols:
        global_mean = 0.523
        df[f"{c}_smoothed"] = (df["asof_pitcher_n"] * df[c].fillna(global_mean) + C_pitcher * global_mean) / (df["asof_pitcher_n"] + C_pitcher)
        
    batter_rate_cols = [
        "asof_batter_success_rate", "asof_batter_middle_rate"
    ]
    for c in batter_rate_cols:
        global_mean = 0.523
        df[f"{c}_smoothed"] = (df["asof_batter_n"] * df[c].fillna(global_mean) + C_batter * global_mean) / (df["asof_batter_n"] + C_batter)

    df["diff_prev1_success"] = df["asof_pitcher_prev1_game_success_rate"] - df["asof_pitcher_success_rate_smoothed"]
    df["diff_prev3_success"] = df["asof_pitcher_prev3_game_success_rate"] - df["asof_pitcher_success_rate_smoothed"]
    df["diff_prev5_success"] = df["asof_pitcher_prev5_game_success_rate"] - df["asof_pitcher_success_rate_smoothed"]
    
    df["diff_prev1_middle"] = df["asof_pitcher_prev1_game_middle_rate"] - df["asof_pitcher_middle_rate_smoothed"]
    df["diff_prev3_middle"] = df["asof_pitcher_prev3_game_middle_rate"] - df["asof_pitcher_middle_rate_smoothed"]
    df["diff_prev5_middle"] = df["asof_pitcher_prev5_game_middle_rate"] - df["asof_pitcher_middle_rate_smoothed"]
    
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
        encoded = np.array([mapping.get(v, -1) for v in vals], dtype=int)
        out_dict[c] = encoded
    for c in num_cols:
        med = num_medians[c]
        vals = df[c].values.astype(np.float32)
        vals = np.where(np.isnan(vals), med, vals)
        out_dict[c] = vals
    return pd.DataFrame(out_dict)

def merge_predictions(sub, ids, preds):
    # 1. Direct row index assignment if row count matches (100% reliable)
    if len(sub) == len(preds):
        sub[TARGET_COL] = preds
        return sub

    # 2. String key matching fallback
    pred_map = {str(k).strip(): v for k, v in zip(ids, preds)}
    values = []
    for rid, cur in zip(sub[ID_COL], sub[TARGET_COL]):
        s_rid = str(rid).strip()
        p = pred_map.get(s_rid, cur)
        values.append(p)
    sub[TARGET_COL] = values
    return sub

def save_submission(path, sub):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sub.to_csv(path, index=False, encoding="utf-8")

def resolve_file(given_path, candidates):
    if given_path and os.path.exists(given_path):
        return os.path.abspath(given_path)
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return given_path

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
        os.path.join(BASE_DIR, "..", "data", "test.csv"),
        os.path.join(BASE_DIR, "data", "test.csv"),
        "./data/test.csv",
        "../data/test.csv",
        "baseline/open/data/test.csv"
    ]
    sub_candidates = [
        args.sample_submission,
        os.path.join(BASE_DIR, "..", "data", "sample_submission.csv"),
        os.path.join(BASE_DIR, "data", "sample_submission.csv"),
        "./data/sample_submission.csv",
        "../data/sample_submission.csv",
        "baseline/open/data/sample_submission.csv"
    ]
    model_candidates = [
        args.model_dir,
        os.path.join(BASE_DIR, "model"),
        "./model"
    ]

    TEST_PATH = resolve_file(args.test, test_candidates)
    SAMPLE_SUB_PATH = resolve_file(args.sample_submission, sub_candidates)
    MODEL_DIR_PATH = resolve_file(args.model_dir, model_candidates)
    MODEL_PATH = os.path.join(MODEL_DIR_PATH, "ensemble_pipeline.pkl")
    OUT_PATH = os.path.abspath(args.output)

    print(f"Load model from {MODEL_PATH}...")
    pipeline = joblib.load(MODEL_PATH)
    print(" OK. Pipeline loaded.")

    cat_maps = pipeline["cat_maps"]
    num_medians = pipeline["num_medians"]
    trained_fold_models = pipeline.get("trained_fold_models", [])
    weights = pipeline["weights"]
    calibrator = pipeline.get("calibrator", None)
    cat_cols = pipeline["cat_cols"]
    num_cols = pipeline["num_cols"]
    trackman_meta_dict = pipeline.get("trackman_meta_dict", None)
    n_folds = len(trained_fold_models)

    print(f"Load test data from {TEST_PATH}...")
    test = load_test(TEST_PATH)
    sub = load_sample_submission(SAMPLE_SUB_PATH)

    ids = test[ID_COL].tolist()
    df_feat = engineer_features(test, trackman_meta_dict)
    X_test = transform_preprocessor(df_feat, cat_cols, num_cols, cat_maps, num_medians)

    raw_pred = np.zeros(len(test), dtype=float)
    total_w = sum(weights.values())

    for fold_models in trained_fold_models:
        for m_name, model in fold_models.items():
            w = weights.get(m_name, 0.0)
            if w > 0:
                pred_m = clip_prob(model.predict(X_test))
                raw_pred += (pred_m * w) / n_folds

    if total_w > 0:
        raw_pred = raw_pred / total_w
    raw_pred = clip_prob(raw_pred)

    if calibrator is not None:
        final_pred = clip_prob(calibrator.transform(raw_pred))
    else:
        final_pred = raw_pred

    sub = merge_predictions(sub, ids, final_pred)

    save_submission(OUT_PATH, sub)
    save_submission("./submission.csv", sub)
    save_submission("./output/submission.csv", sub)
    print(f"Saved submission with {len(sub)} rows successfully!")

if __name__ == "__main__":
    main()
"""

def fix_zip():
    os.makedirs(SUBMIT_ZIPS_DIR, exist_ok=True)
    requirements_text = "catboost\nxgboost\nlightgbm\nscikit-learn\npandas\nnumpy\njoblib\n"

    print(f"Creating updated zip file: {OUTPUT_ZIP}")
    with zipfile.ZipFile(OUTPUT_ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr("script.py", SCRIPT_CONTENT)
        z.writestr("requirements.txt", requirements_text)
        if os.path.exists(MODEL_PKL):
            z.write(MODEL_PKL, "model/ensemble_pipeline.pkl")
            print(f"Added model artifact: {MODEL_PKL} -> model/ensemble_pipeline.pkl")

    shutil.copy(OUTPUT_ZIP, FINAL_SUBMIT_ZIP)
    shutil.copy(OUTPUT_ZIP, ROOT_SUBMIT)
    print(f"Updated {FINAL_SUBMIT_ZIP} and {ROOT_SUBMIT}")

if __name__ == "__main__":
    fix_zip()
