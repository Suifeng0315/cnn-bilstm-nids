from pathlib import Path  # path handling

import joblib  # joblib for loading the task configuration

from nids_paths import DATA_DIR, MERGED_UNSW_CSV, RESULTS_DIR  # shared path configuration
from preprocessing import preprocess_and_save  # pre-processing entry point
from trainer import run_kfold_and_test  # training and testing entry point


def main():  # main entry point
    project_dir = RESULTS_DIR / "single_run"  # output folder for a single run (model, figures and metrics are written here)
    project_dir.mkdir(parents=True, exist_ok=True)
    MERGED_UNSW_CSV.parent.mkdir(parents=True, exist_ok=True)
    processed_data = project_dir / "processed_data.npz"  # path of the pre-processed data file
    merged_csv = MERGED_UNSW_CSV  # path of the merged raw CSV file
    task_config_path = project_dir / "task_config.pkl"  # path of the task configuration file
    missing_artifacts = not processed_data.exists() or not task_config_path.exists()  # are the final pre-processing artefacts missing?
    needs_preprocess = missing_artifacts  # pre-processing is needed if the final artefacts are missing

    if not needs_preprocess:  # artefacts exist: check that the configuration matches
        task_config = joblib.load(task_config_path)  # load the existing task configuration
        needs_preprocess = task_config.get("dataset_name") != "UNSW_NB15" or task_config.get("task_type") != "multiclass"  # does the configuration match the current multiclass task?

    if needs_preprocess:  # pre-processing must be (re-)run
        print("Starting preprocessing for UNSW_NB15 multiclass classification...")  # report that pre-processing is starting
        preprocess_and_save(  # run pre-processing to create the training inputs
            data_dir=DATA_DIR,  # raw data folder (default: data/raw)
            processed_data_path=processed_data,  # where to save the pre-processed data
            merged_csv_path=merged_csv,  # where to save the merged CSV
            task_config_path=task_config_path,  # where to save the task configuration
            force_rebuild_merged=missing_artifacts,  # rebuild the merged file if the final artefacts are missing, to avoid reusing incomplete results
        )  # end of pre-processing call
    else:  # usable pre-processed artefacts already exist
        print("Processed artifacts found, skipping preprocessing...")  # report that pre-processing is skipped

    run_kfold_and_test(processed_data)  # run training and the final test


if __name__ == "__main__":  # when run as a script
    main()  # start the program
