"""Run all experiments required for the revision, in priority order (Windows / Linux / macOS; resumable).

Usage (in a terminal at the repository root):
    python src/run_all.py --check                 # check the environment, data and GPU only; no training
    python src/run_all.py --quick                 # smoke test: 2 arms × 2 seeds × 2 folds × 1 epoch (about 10–20 minutes)
    python src/run_all.py --dry-run               # list the experiments that would be run
    python src/run_all.py --tier 1                # first priority (core comparison, 10 seeds)
    python src/run_all.py --tier 1 2 3            # everything
    python src/run_all.py --only smote-1          # only arms whose name contains smote-1
    python src/run_all.py --tier 3 --cic-dir D:/data/MachineLearningCVE   # default: data/raw/MachineLearningCVE
Raw data are read from data/raw/ and results are written to results/ by default (override with NIDS_DATA_DIR / NIDS_RESULTS_DIR).
Completed arms (folders that already contain summary_mean_std.csv) are skipped; add --force to re-run them.
The full output of each arm is written to results/logs/<arm folder>.log, and the status to logs/run_all_status.json.
stats_tests.py and collect_results.py are run automatically at the end.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # src/ directory (code)
sys.path.insert(0, str(ROOT))
from nids_paths import DATA_DIR, DEFAULT_CIC_DIR, PATH_ENV_VARS, RESULTS_DIR  # noqa: E402

LOGS = RESULTS_DIR / "logs"

# (tier, display name, environment variables, number of seeds, external data required)
ARMS = [
    (1, "Baseline", {}, 10, None),
    (1, "SMOTE-1", {"NIDS_AUGMENTATION": "smote", "NIDS_AUG_LEVEL": "1"}, 10, None),
    (1, "SMOTENC-1", {"NIDS_AUGMENTATION": "smotenc", "NIDS_AUG_LEVEL": "1"}, 10, None),
    (1, "CGAN-1", {"NIDS_AUGMENTATION": "cgan", "NIDS_AUG_LEVEL": "1"}, 10, None),
    (1, "Weighted CE", {"NIDS_LOSS": "weighted_ce"}, 10, None),
    (1, "Focal loss", {"NIDS_LOSS": "focal"}, 10, None),
    (2, "SMOTE-2", {"NIDS_AUGMENTATION": "smote", "NIDS_AUG_LEVEL": "2"}, 5, None),
    (2, "SMOTE-3", {"NIDS_AUGMENTATION": "smote", "NIDS_AUG_LEVEL": "3"}, 5, None),
    (2, "SMOTENC-2", {"NIDS_AUGMENTATION": "smotenc", "NIDS_AUG_LEVEL": "2"}, 5, None),
    (2, "SMOTENC-3", {"NIDS_AUGMENTATION": "smotenc", "NIDS_AUG_LEVEL": "3"}, 5, None),
    (2, "CGAN-2", {"NIDS_AUGMENTATION": "cgan", "NIDS_AUG_LEVEL": "2"}, 5, None),
    (2, "CGAN-3", {"NIDS_AUGMENTATION": "cgan", "NIDS_AUG_LEVEL": "3"}, 5, None),
    (2, "Borderline-SMOTE-1", {"NIDS_AUGMENTATION": "borderline", "NIDS_AUG_LEVEL": "1"}, 5, None),
    (2, "ADASYN-1", {"NIDS_AUGMENTATION": "adasyn", "NIDS_AUG_LEVEL": "1"}, 5, None),
    (2, "Feature-order permutation", {"NIDS_FEATURE_PERMUTATION": "1"}, 5, None),
    (3, "Time-window split: Baseline", {"NIDS_SPLIT": "time_group"}, 5, None),
    (3, "Time-window split: SMOTE-1", {"NIDS_SPLIT": "time_group", "NIDS_AUGMENTATION": "smote"}, 5, None),
    (3, "Time-window split: SMOTENC-1", {"NIDS_SPLIT": "time_group", "NIDS_AUGMENTATION": "smotenc"}, 5, None),
    (3, "Time-window split: CGAN-1", {"NIDS_SPLIT": "time_group", "NIDS_AUGMENTATION": "cgan"}, 5, None),
    (3, "Official split: Baseline", {"NIDS_SPLIT": "official"}, 5, "official"),
    (3, "Official split: SMOTE-1", {"NIDS_SPLIT": "official", "NIDS_AUGMENTATION": "smote"}, 5, "official"),
    (3, "Official split: SMOTENC-1", {"NIDS_SPLIT": "official", "NIDS_AUGMENTATION": "smotenc"}, 5, "official"),
    (3, "Official split: CGAN-1", {"NIDS_SPLIT": "official", "NIDS_AUGMENTATION": "cgan"}, 5, "official"),
    (3, "CIC-IDS2017: Baseline", {"NIDS_DATASET": "CICIDS2017"}, 5, "cic"),
    (3, "CIC-IDS2017: SMOTE-1", {"NIDS_DATASET": "CICIDS2017", "NIDS_AUGMENTATION": "smote"}, 5, "cic"),
    (3, "CIC-IDS2017: CGAN-1", {"NIDS_DATASET": "CICIDS2017", "NIDS_AUGMENTATION": "cgan"}, 5, "cic"),
    (3, "CIC-IDS2017: Weighted CE", {"NIDS_DATASET": "CICIDS2017", "NIDS_LOSS": "weighted_ce"}, 5, "cic"),
]


def clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NIDS_") or k in PATH_ENV_VARS}
    env.update(extra)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def output_dir_name(arm_env, runs):
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("NIDS_")}
    try:
        os.environ.update(arm_env)
        sys.path.insert(0, str(ROOT))
        from run_experiments import _arm_name
        return f"experiments_{_arm_name()}_{runs}runs"
    finally:
        for k in arm_env:
            os.environ.pop(k, None)
        os.environ.update(saved)


def check(args):
    ok = True
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    for mod in ("numpy", "pandas", "sklearn", "scipy", "imblearn", "torch", "matplotlib", "seaborn", "joblib", "openpyxl"):
        try:
            m = __import__(mod)
            print(f"  [OK] {mod} {getattr(m, '__version__', '')}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"  [MISSING] {mod}: {exc}")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  [OK] GPU: {torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda}")
        else:
            print("  [WARNING] torch.cuda.is_available() = False: training will use the CPU and be many times slower. Please install the CUDA build of PyTorch.")
    except Exception:  # noqa: BLE001
        pass
    print(f"  Data directory: {DATA_DIR}")
    print(f"  Results directory: {RESULTS_DIR}")
    raw = sorted(DATA_DIR.glob("UNSW-NB15_*.csv"))
    print(f"  [{'OK' if len(raw) == 4 else 'MISSING'}] UNSW-NB15 raw files: {[p.name for p in raw]}")
    ok &= len(raw) == 4
    off = all((DATA_DIR / n).exists() for n in ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"))
    print(f"  [{'OK' if off else 'OPTIONAL'}] Official split files UNSW_NB15_training-set.csv / testing-set.csv {'found' if off else 'not found (official-split arms will be skipped)'}")
    cic = Path(args.cic_dir) if args.cic_dir else None
    cic_ok = bool(cic and cic.exists() and list(cic.glob("*.csv")))
    print(f"  [{'OK' if cic_ok else 'OPTIONAL'}] CIC-IDS2017 directory {'found' if cic_ok else 'not specified or empty (external-validation arms will be skipped)'}")
    try:
        import psutil
        print(f"  Memory: {psutil.virtual_memory().total / 2**30:.0f} GB (≥ 16 GB recommended)")
    except ImportError:
        pass
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, nargs="+", default=[1])
    ap.add_argument("--only", default=None, help="run only arms whose name or folder name contains this string")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test; results must not be used in the paper")
    ap.add_argument("--amp", action="store_true", help="enable mixed precision (faster on GPU)")
    ap.add_argument("--cic-dir", default=os.environ.get("NIDS_CIC_DIR") or (str(DEFAULT_CIC_DIR) if DEFAULT_CIC_DIR.exists() else None))
    ap.add_argument("--no-post", action="store_true", help="do not run the statistics and result collection at the end")
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)

    if args.check:
        sys.exit(0 if check(args) else 1)

    if args.quick:
        plan = [(0, n, e, 2, None) for t, n, e, r, d in ARMS if n in ("Baseline", "SMOTE-1")]
        common = {"NIDS_EPOCHS": "1", "NIDS_FOLDS": "2"}
    else:
        plan = [a for a in ARMS if a[0] in args.tier]
        common = {}
    if args.amp:
        common["NIDS_AMP"] = "1"
    if args.only:
        plan = [a for a in plan if args.only.lower() in a[1].lower() or args.only.lower() in output_dir_name(a[2], a[3]).lower()]

    status_path = LOGS / "run_all_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    official_ok = all((DATA_DIR / n).exists() for n in ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"))
    cic_ok = bool(args.cic_dir and Path(args.cic_dir).exists())

    print(f"Planned arms: {len(plan)}")
    for tier, name, arm_env, runs, need in plan:
        out = output_dir_name(arm_env, runs)
        done = (RESULTS_DIR / out / "summary_mean_std.csv").exists()
        skip = (need == "official" and not official_ok) or (need == "cic" and not cic_ok)
        tag = "completed, skipped" if done and not args.force else ("missing data, skipped" if skip else "pending")
        print(f"  [T{tier}] {name:32s} {runs:2d} seeds -> {out}  ({tag})")
    if args.dry_run:
        return

    for tier, name, arm_env, runs, need in plan:
        out = output_dir_name(arm_env, runs)
        if (RESULTS_DIR / out / "summary_mean_std.csv").exists() and not args.force:
            continue
        if (need == "official" and not official_ok) or (need == "cic" and not cic_ok):
            status[out] = {"name": name, "status": "skipped (missing data)"}
            continue
        env = clean_env({**arm_env, **common, "NIDS_NUM_RUNS": str(runs)})
        if need == "cic":
            env["NIDS_CIC_DIR"] = str(args.cic_dir)
        log_path = LOGS / f"{out}.log"
        print(f"\n===== [{time.strftime('%H:%M:%S')}] Starting {name} ({runs} seeds) -> {out}, log {log_path.name} =====", flush=True)
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, "-u", "run_experiments.py"], cwd=ROOT, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                log.write(line)
                if any(k in line for k in ("Training fold", "Fold ", "Early Stopping", "Loading global best", "Error", "Traceback", "Processed data")):
                    print("   " + line.rstrip()[:160], flush=True)
            rc = proc.wait()
        minutes = (time.time() - t0) / 60
        status[out] = {"name": name, "status": "ok" if rc == 0 else f"failed (exit {rc})", "minutes": round(minutes, 1),
                       "finished": time.strftime("%Y-%m-%d %H:%M")}
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"===== {name}: {'done' if rc == 0 else 'failed, see log'}, elapsed {minutes:.1f} min =====", flush=True)

    if args.no_post or args.quick:
        return
    base = RESULTS_DIR / "experiments_baseline_10runs"
    arms = [RESULTS_DIR / d for d in ("experiments_smote-1_10runs", "experiments_smotenc-1_10runs", "experiments_cgan-1_10runs",
                               "experiments_baseline_weighted_ce_10runs", "experiments_baseline_focal_10runs")]
    arms = [a for a in arms if (a / "all_test_metrics.csv").exists()]
    if (base / "all_test_metrics.csv").exists() and arms:
        subprocess.run([sys.executable, "stats_tests.py", "--baseline", str(base), "--arms", *map(str, arms),
                        "--out", str(RESULTS_DIR / "stats_results")], cwd=ROOT)
    if (ROOT / "collect_results.py").exists():
        subprocess.run([sys.executable, "collect_results.py"], cwd=ROOT)
    else:
        print("[NOTE] collect_results.py not found; skipping result collection.")


if __name__ == "__main__":
    main()
