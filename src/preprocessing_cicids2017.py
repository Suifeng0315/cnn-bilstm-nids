"""External validation (Q9): CIC-IDS2017 (MachineLearningCVE CSVs) in the same v2 format.

Same protocol as UNSW-NB15: identifier/port fields removed, inf -> NaN, stratified 75/25 split
first, and *no* fitted statistic computed here (imputation/scaling happen per fold in trainer.py).
Usage:  NIDS_DATASET=CICIDS2017 NIDS_CIC_DIR=/path/to/MachineLearningCVE python src/run_experiments.py
        (NIDS_CIC_DIR defaults to data/raw/MachineLearningCVE)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# 8-class grouping (Heartbleed, 11 records, is dropped because it cannot populate 5 CV folds).
LABEL_MAP = {
    "BENIGN": "Normal",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS slowloris": "DoS", "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS", "PortScan": "PortScan",
    "FTP-Patator": "BruteForce", "SSH-Patator": "BruteForce",
    "Web Attack \x96 Brute Force": "WebAttack", "Web Attack \x96 XSS": "WebAttack",
    "Web Attack \x96 Sql Injection": "WebAttack", "Web Attack � Brute Force": "WebAttack",
    "Web Attack � XSS": "WebAttack", "Web Attack � Sql Injection": "WebAttack",
    "Web Attack - Brute Force": "WebAttack", "Web Attack - XSS": "WebAttack", "Web Attack - Sql Injection": "WebAttack",
    "Bot": "Bot", "Infiltration": "Infiltration",
}
DROP_COLUMNS = {"Destination Port", "Fwd Header Length.1", "Flow ID", "Source IP", "Source Port",
                "Destination IP", "Timestamp", "Protocol"}


def preprocess_cicids2017(cic_dir, processed_data_path, task_config_path, test_size=0.25, random_state=42, dedup=False):
    cic_dir = Path(cic_dir)
    files = sorted(cic_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CIC-IDS2017 CSV files in {cic_dir}")
    frames = []
    for f in files:
        df = pd.read_csv(f, encoding="latin1", low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    labels = df["Label"].astype(str).str.strip().map(lambda s: LABEL_MAP.get(s, LABEL_MAP.get(s.replace("�", "\x96"))))
    keep = labels.notna().to_numpy()
    df, labels = df.loc[keep].reset_index(drop=True), labels[keep].reset_index(drop=True)
    feats = df.drop(columns=[c for c in df.columns if c in DROP_COLUMNS or c == "Label"])
    feats = feats.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if dedup:
        dup = pd.concat([feats, labels.rename("_y")], axis=1).duplicated().to_numpy()
        feats, labels = feats.loc[~dup].reset_index(drop=True), labels[~dup].reset_index(drop=True)
    names = sorted(labels.unique())
    class_names = ["Normal"] + [n for n in names if n != "Normal"]
    y = labels.map({n: i for i, n in enumerate(class_names)}).to_numpy(np.int64)
    X = feats.to_numpy(np.float32)
    dev_idx, test_idx = train_test_split(np.arange(len(y)), test_size=test_size, random_state=random_state, stratify=y)
    dev_idx, test_idx = np.sort(dev_idx), np.sort(test_idx)
    np.savez_compressed(
        processed_data_path, X_dev_raw=X[dev_idx], y_train=y[dev_idx], X_test_raw=X[test_idx], y_test=y[test_idx],
        groups_dev=np.array([], np.int64), categorical_indices=np.array([], np.int64),
        feature_names=np.array(list(feats.columns), dtype=object), class_names=np.array(class_names, dtype=object),
    )
    dist = lambda arr: {class_names[i]: int((arr == i).sum()) for i in range(len(class_names))}
    cfg = {"task_type": "multiclass", "dataset_name": "CICIDS2017", "class_names": class_names,
           "num_features": int(X.shape[1]), "split_mode": "stratified", "pipeline_version": "v2_leakage_free",
           "train_class_distribution": dist(y[dev_idx]), "test_class_distribution": dist(y[test_idx]),
           "random_state": random_state, "test_size": test_size, "dedup": dedup}
    joblib.dump(cfg, task_config_path)
    Path(processed_data_path).with_name("preprocessing_summary.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg["train_class_distribution"]))
    return cfg
