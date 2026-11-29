import codecs  # codecs for checking whether a file can be decoded with a candidate encoding
import json  # json for saving the pre-processing summary
from pathlib import Path  # path handling

import joblib  # joblib for persisting objects
import matplotlib  # matplotlib
import numpy as np  # numpy for numerical computation
import pandas as pd  # pandas for tabular data
from sklearn.model_selection import train_test_split  # train/test split
from sklearn.preprocessing import StandardScaler  # standardisation

matplotlib.use("Agg")  # non-interactive plotting backend
import matplotlib.pyplot as plt  # plotting interface


RAW_CSV_PATTERN = "UNSW-NB15_*.csv"  # matches the raw UNSW-NB15 part files only
MERGED_CSV_NAME = "unsw_nb15_merged.csv"  # file name of the merged CSV
DEFAULT_PROCESSED_PATH = "processed_data.npz"  # file name of the pre-processed data
DEFAULT_TASK_CONFIG = "task_config.pkl"  # file name of the task configuration
MERGE_CHUNK_SIZE = 100000  # rows per chunk when reading in chunks
CSV_READ_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin1")  # candidate encodings, in order, for reading the raw CSV files
CATEGORICAL_FEATURE_COLUMNS = {"proto", "state", "service"}  # categorical feature columns to keep and encode
COLUMN_ALIASES = {"ct_src_ ltm": "ct_src_ltm"}  # fix malformed column names in the raw header
RAW_TO_OFFICIAL_FEATURE_NAMES = {  # map field names of the four raw files to those of the official training set
    "Spkts": "spkts",
    "Dpkts": "dpkts",
    "Sload": "sload",
    "Dload": "dload",
    "smeansz": "smean",
    "dmeansz": "dmean",
    "res_bdy_len": "response_body_len",
    "Sjit": "sjit",
    "Djit": "djit",
    "Sintpkt": "sinpkt",
    "Dintpkt": "dinpkt",
}  # end of field mapping
OFFICIAL_42_FEATURES = [  # the 42 features of the official training set (excluding id, attack_cat and label)
    "dur",
    "proto",
    "service",
    "state",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "swin",
    "stcpb",
    "dtcpb",
    "dwin",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_flw_http_mthd",
    "ct_src_ltm",
    "ct_srv_dst",
    "is_sm_ips_ports",
]  # end of the official 42 features
ROW_MISSING_COUNT_THRESHOLD = 3  # missing-field threshold for dropping records (legacy v1 mode only)
# ---- v2 (leakage-free) switches, all set via environment variables; the defaults are the settings used in the revised manuscript ----
import os  # noqa: E402
LEGACY_ROW_FILTER = int(os.environ.get("NIDS_LEGACY_ROW_FILTER", "0")) == 1  # 1 = reproduce the v1 filter "drop Normal records with many missing values"; off by default
SPLIT_MODE = os.environ.get("NIDS_SPLIT", "stratified")  # stratified | time_group | official
TIME_WINDOW_SEC = int(os.environ.get("NIDS_TIME_WINDOW_SEC", "300"))  # capture time window (seconds) for time_group mode
DEDUP = int(os.environ.get("NIDS_DEDUP", "0")) == 1  # 1 = remove exact duplicate records (features + label) before splitting
OFFICIAL_TRAIN_CSV = "UNSW_NB15_training-set.csv"  # file name of the official training set
OFFICIAL_TEST_CSV = "UNSW_NB15_testing-set.csv"  # file name of the official testing set


def _write_excel(writer_callback, output_path: Path):
    try:
        import openpyxl  # noqa: F401
    except Exception:
        print(f"Skip Excel export because openpyxl is not available: {output_path.name}")
        return
    writer_callback()


def _normalize_columns(columns):  # normalise column names
    normalized = []  # list of normalised column names
    counts = {}  # counts of duplicated column names
    for column in columns:  # iterate over the raw column names
        name = str(column).strip().replace("\ufeff", "")  # strip whitespace and the BOM
        name = COLUMN_ALIASES.get(name, name)  # correct known malformed column names
        if not name:  # empty column name
            name = "unnamed"  # default name for an unnamed column
        if name in counts:  # column name already seen
            counts[name] += 1  # increment its duplicate count
            name = f"{name}.{counts[name]}"  # append a numeric suffix to the duplicate
        else:  # first occurrence of the column name
            counts[name] = 0  # initialise its count
        normalized.append(name)  # add the processed name to the result
    return normalized  # return the normalised column names


def discover_raw_csv_files(data_dir):  # find the raw CSV files
    data_dir = Path(data_dir)  # convert the input folder to a Path
    csv_files = sorted(data_dir.glob(RAW_CSV_PATTERN))  # collect the raw part files in file-name order
    if not csv_files:  # no raw CSV file found
        raise FileNotFoundError(f"No raw CSV files matching {RAW_CSV_PATTERN} were found in {data_dir}")  # raise a missing-file error
    return csv_files  # return the raw CSV files found


def _can_decode_file(file_path, encoding, chunk_size=1024 * 1024):  # check whether a file can be fully decoded with the given encoding
    decoder = codecs.getincrementaldecoder(encoding)(errors="strict")  # incremental decoder, to avoid loading the whole file at once
    with Path(file_path).open("rb") as file_obj:  # read the raw file in binary chunks
        while True:  # read until the end of the file
            chunk = file_obj.read(chunk_size)  # read a fixed-size chunk
            if not chunk:  # end of file reached
                break  # leave the loop
            decoder.decode(chunk)  # strictly decode the current chunk
        decoder.decode(b"", final=True)  # flush the remaining buffer and finish the check
    return True  # no exception: the encoding is usable


def _detect_csv_encoding(csv_file):  # detect a usable encoding for a CSV file
    last_error = None  # last decoding error
    for encoding in CSV_READ_ENCODINGS:  # try the candidate encodings in order
        try:  # validate the whole file with the current encoding
            _can_decode_file(csv_file, encoding)  # can the current encoding decode the whole file?
            print(f"Detected encoding for {Path(csv_file).name}: {encoding}")  # report the detected encoding for troubleshooting
            return encoding  # return the first encoding that works
        except UnicodeDecodeError as exc:  # the current encoding cannot decode the file
            last_error = exc  # keep the latest error so that it can be raised at the end
    raise UnicodeDecodeError(  # all candidate encodings failed: raise an explicit error
        last_error.encoding if last_error else "unknown",  # encoding name from the original error
        last_error.object if last_error else b"",  # bytes from the original error
        last_error.start if last_error else 0,  # start position from the original error
        last_error.end if last_error else 1,  # end position from the original error
        f"Unable to decode CSV file: {Path(csv_file).name}",  # clearer error message
    )  # end of raise


def _get_reference_columns(csv_file):  # read the reference header from the first CSV file
    encoding = _detect_csv_encoding(csv_file)  # detect the encoding of the first file
    columns = pd.read_csv(csv_file, nrows=0, encoding=encoding).columns.tolist()  # read the header only
    return _normalize_columns(columns)  # return the normalised header


def _read_raw_csv_in_chunks(csv_file, chunksize, header, column_names=None):  # chunked reader for a raw CSV file with a known header
    encoding = _detect_csv_encoding(csv_file)  # detect the actual encoding of the raw CSV file
    read_kwargs = {  # pandas read arguments
        "low_memory": False,  # disable low-memory mode to reduce inconsistent type inference
        "chunksize": chunksize,  # chunk size
        "encoding": encoding,  # use the detected encoding
        "header": header,  # whether the file has its own header
    }  # end of read arguments
    if column_names is not None:  # a common set of column names is given
        read_kwargs["names"] = column_names  # read a header-less file with the common column names
    return pd.read_csv(csv_file, **read_kwargs)  # return the chunked reader


def merge_csv_files(data_dir, merged_csv_path, force_rebuild=False):  # merge several CSV files
    data_dir = Path(data_dir)  # convert the data folder to a Path
    merged_csv_path = Path(merged_csv_path)  # convert the merged-file path to a Path
    if merged_csv_path.exists() and merged_csv_path.stat().st_size > 0 and not force_rebuild:  # the merged file exists, is non-empty and may be reused
        print(f"Using existing merged file: {merged_csv_path.name}")  # report reuse of the existing merged file
        return merged_csv_path, []  # return the existing merged file

    csv_files = discover_raw_csv_files(data_dir)  # list of raw CSV files
    reference_columns = _get_reference_columns(csv_files[0])  # reference column names from the first file
    temp_merged_csv_path = merged_csv_path.with_suffix(f"{merged_csv_path.suffix}.tmp")  # temporary output path for the merge

    if merged_csv_path.exists():  # the merged file exists but is empty or must be rebuilt
        merged_csv_path.unlink()  # delete the old merged file
    if temp_merged_csv_path.exists():  # a temporary file is left over from an interrupted run
        temp_merged_csv_path.unlink()  # delete it so that it cannot contaminate this run

    merged_columns = None  # common column order
    write_header = True  # whether to write the header
    total_rows = 0  # total number of merged rows

    try:  # build the complete merge in a temporary file, then atomically replace the final file
        for file_index, csv_file in enumerate(csv_files):  # iterate over the raw CSV files
            has_header = file_index == 0  # only the first raw file has a header
            reader = _read_raw_csv_in_chunks(  # chunked reader that matches the file structure
                csv_file,  # the CSV file to read
                MERGE_CHUNK_SIZE,  # chunk size
                header=0 if has_header else None,  # read the header of the first file; treat the others as header-less
                column_names=None if has_header else reference_columns,  # later files reuse the header of the first file
            )  # end of reader creation

            for chunk in reader:  # process the current CSV file chunk by chunk
                if has_header:  # first file (with header)
                    chunk.columns = _normalize_columns(chunk.columns)  # normalise the column names of this chunk
                else:  # later, header-less file
                    chunk.columns = reference_columns  # apply the reference column names

                if len(chunk.columns) != len(reference_columns):  # the column count differs from the reference header
                    raise ValueError(f"{csv_file.name} column count does not match the reference header.")  # raise a column-count mismatch error

                chunk["source_file"] = csv_file.name  # record the source file of this chunk

                if merged_columns is None:  # first chunk
                    merged_columns = list(chunk.columns)  # record the column order of the first chunk
                else:  # not the first chunk
                    chunk = chunk.reindex(columns=merged_columns)  # reorder the columns to the common order

                chunk.to_csv(  # append this chunk to the temporary merged file
                    temp_merged_csv_path,  # temporary merged-file path
                    mode="a",  # append mode
                    index=False,  # do not write the index
                    header=write_header,  # write the header only when required
                    encoding="utf-8-sig",  # save as UTF-8 with BOM
                )  # end of chunk write
                write_header = False  # no header for later chunks
                total_rows += len(chunk)  # count merged rows
    except Exception:  # any error during merging
        if temp_merged_csv_path.exists():  # a temporary file has been created
            temp_merged_csv_path.unlink()  # delete the incomplete temporary file so that it cannot be reused
        raise  # re-raise the original error

    temp_merged_csv_path.replace(merged_csv_path)  # atomically replace the final merged file with the complete temporary file
    print(f"Merged {len(csv_files)} files and {total_rows} rows into {merged_csv_path.name}")  # report completion of the merge
    return merged_csv_path, csv_files  # return the merged-file path and the list of raw files


def _drop_low_value_columns(df):  # drop low-value feature columns
    drop_candidates = [  # columns that carry little information or would leak the label
        "srcip",  # source IP address: high-cardinality identifier
        "sport",  # source port: not kept in the official training set
        "dstip",  # destination IP address: high-cardinality identifier
        "dsport",  # destination port: not kept in the official training set
        "Stime",  # start timestamp: mainly acts as an identifier for this task
        "Ltime",  # end timestamp: mainly acts as an identifier for this task
        "attack_cat",  # the raw attack category would directly leak the binary label
        "source_file",  # source file name: derived identifier
    ]  # end of drop list
    present = [col for col in drop_candidates if col in df.columns]  # columns from the drop list that are present
    if present:  # there are columns to drop
        df = df.drop(columns=present)  # drop them
    return df  # return the reduced table


def _clean_attack_categories(series):  # clean the raw attack-category labels
    labels = series.fillna("Normal").astype(str).str.strip()  # fill missing values with Normal and strip whitespace
    labels = labels.replace({"": "Normal", "nan": "Normal", "None": "Normal"})  # map empty strings and pseudo-missing values to Normal
    return labels  # return the cleaned attack categories


def _prepare_labels(df):  # build the multiclass label names
    if "Label" not in df.columns:  # the label column is missing
        raise KeyError("The merged dataset does not contain a 'Label' column.")  # raise a missing-label error
    numeric_labels = pd.to_numeric(df["Label"], errors="coerce")  # convert the raw label column to numbers safely
    if numeric_labels.isna().any():  # labels that cannot be interpreted
        raise ValueError("The UNSW_NB15 label column contains non-numeric values.")  # raise a label error
    if "attack_cat" in df.columns:  # the raw attack-category column exists
        labels = _clean_attack_categories(df["attack_cat"])  # use the attack category as the label name
    else:  # the attack-category column is missing
        labels = pd.Series(np.where(numeric_labels == 0, "Normal", "UnknownAttack"), index=df.index)  # fallback labels when the attack category is missing
    labels = labels.where(numeric_labels > 0, "Normal")  # use the numeric label as the reference: normal traffic is always Normal
    labels = labels.replace({"Backdoor": "Backdoors"})  # unify a known naming difference between classes
    return labels.astype(str)  # return the cleaned multiclass label names


def _build_class_name_order(label_series):  # build a stable class order
    unique_labels = sorted(set(label_series.astype(str).tolist()))  # all class names in lexicographic order
    non_normal_labels = [label for label in unique_labels if label != "Normal"]  # classes other than Normal
    return ["Normal", *non_normal_labels] if "Normal" in unique_labels else non_normal_labels  # Normal always comes first


def _distribution_to_dict(values, class_names):  # convert a label array to per-class counts
    counts = pd.Series(values).value_counts().to_dict()  # number of samples per class index
    return {class_names[int(index)]: int(counts.get(index, 0)) for index in range(len(class_names))}  # return the counts in class order


def _save_class_distribution_plot(train_distribution, test_distribution, output_path):  # save the train/test class-distribution figure
    class_names = list(train_distribution.keys())  # class order for plotting
    x = np.arange(len(class_names))  # x positions, one per class
    width = 0.38  # bar width
    train_counts = [train_distribution[name] for name in class_names]  # training samples per class
    test_counts = [test_distribution.get(name, 0) for name in class_names]  # test samples per class

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.labelsize": 12,
            "axes.labelweight": "normal",
            "axes.titleweight": "normal",
            "axes.facecolor": "#FFFFFF",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 12,
            "figure.dpi": 600,
            "savefig.dpi": 600,
        }
    )
    plt.figure(figsize=(max(13, len(class_names) * 1.8), 8.2))  # canvas width scales with the number of classes
    train_bars = plt.bar(x - width / 2, train_counts, width=width, label="Train", color="#2F6FA3", edgecolor="#1B3A57", linewidth=0.8)  # training-set bars
    test_bars = plt.bar(x + width / 2, test_counts, width=width, label="Test", color="#2CA58D", edgecolor="#1E6F61", linewidth=0.8)  # test-set bars

    for bars in (train_bars, test_bars):  # add a count label to every bar
        for bar in bars:
            height = int(bar.get_height())  # bar height
            plt.text(  # show the count at the top of the bar
                bar.get_x() + bar.get_width() / 2,  # x coordinate of the text
                height,  # y coordinate: the bar height
                str(height),  # integer sample count
                ha="center",  # centre the text horizontally
                va="bottom",  # align the text with the top of the bar
                fontsize=11,  # compact font size
                rotation=0,  # keep the numbers horizontal
            )  # end of count label

    plt.title("Train/Test Class Distribution", fontsize=17, fontweight="normal")  # figure title
    plt.xlabel("Class", fontsize=14, fontweight="normal")  # x-axis label
    plt.ylabel("Sample Count", fontsize=14, fontweight="normal")  # y-axis label
    plt.xticks(x, class_names, rotation=30, ha="right", fontsize=12)  # class names, rotated to avoid overlap
    plt.yticks(fontsize=12)
    plt.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35, color="#A8A8A8")
    plt.legend(fontsize=12, frameon=True)  # legend
    plt.tight_layout()  # automatic layout
    plt.savefig(output_path, dpi=600, bbox_inches="tight", pad_inches=0.02)  # save the bar chart
    plt.close()  # close the figure to free memory


def _prepare_features(df):  # basic feature cleaning
    feature_df = df.drop(columns=["Label"], errors="ignore").copy()  # drop the label column and copy the features
    feature_df = _drop_low_value_columns(feature_df)  # drop low-value identifier fields
    feature_df = feature_df.rename(columns=RAW_TO_OFFICIAL_FEATURE_NAMES)  # rename raw field names to those of the official training set

    if {"dur", "spkts", "dpkts"}.issubset(feature_df.columns):  # the fields needed to compute the official rate feature are present
        dur = pd.to_numeric(feature_df["dur"], errors="coerce")  # convert duration to numbers safely
        spkts = pd.to_numeric(feature_df["spkts"], errors="coerce")  # convert source packet count to numbers safely
        dpkts = pd.to_numeric(feature_df["dpkts"], errors="coerce")  # convert destination packet count to numbers safely
        packet_events = np.maximum(spkts.fillna(0) + dpkts.fillna(0) - 1, 0)  # numerator of rate, as defined in the official training set
        feature_df["rate"] = np.where(dur > 0, packet_events / dur, 0.0)  # reconstruct the official rate feature from the duration

    missing_official_columns = [column for column in OFFICIAL_42_FEATURES if column not in feature_df.columns]  # official features that are missing
    if missing_official_columns:  # the 42 official features cannot all be obtained
        raise KeyError(f"Missing official UNSW_NB15 features: {missing_official_columns}")  # raise a missing-official-field error
    feature_df = feature_df.loc[:, OFFICIAL_42_FEATURES].copy()  # select the 42 official features in the official order

    for column in feature_df.columns:  # iterate over all feature columns
        if column in CATEGORICAL_FEATURE_COLUMNS:  # categorical feature
            feature_df[column] = feature_df[column].fillna("missing").astype(str).str.strip()  # keep strings for encoding later
            feature_df[column] = feature_df[column].replace({"": "missing", "nan": "missing", "None": "missing"})  # unify the missing-value placeholder
        else:  # numeric feature
            if feature_df[column].dtype == object:  # the column is still of string / object type
                cleaned = feature_df[column].astype(str).str.strip()  # strip whitespace first
                cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan})  # convert pseudo-missing values to NaN
                feature_df[column] = pd.to_numeric(cleaned, errors="coerce")  # convert to numbers
            else:  # the column is already numeric
                feature_df[column] = pd.to_numeric(feature_df[column], errors="coerce")  # make sure it is numeric

    feature_df = feature_df.replace([np.inf, -np.inf], np.nan)  # replace positive and negative infinity with NaN
    return feature_df  # return the cleaned features


def _encode_categorical_features(df):  # stable encoding of categorical features
    categorical_columns = [column for column in df.columns if column in CATEGORICAL_FEATURE_COLUMNS]  # categorical columns that are kept
    categorical_mappings = {}  # category mappings
    for column in categorical_columns:  # iterate over the categorical columns
        values = df[column].fillna("missing").astype(str).str.strip()  # unify the string representation again
        values = values.replace({"": "missing", "nan": "missing", "None": "missing"})  # map pseudo-missing values again
        categories = sorted(values.unique().tolist())  # fixed category order for a stable encoding
        categorical_mappings[column] = categories  # keep the category list of this column for later reuse
        df[column] = pd.Categorical(values, categories=categories).codes.astype(np.int32)  # encode the categories as integers
    return df, categorical_mappings  # return the encoded features and category mappings


def _drop_rows_with_many_missing_values(X_df, y, threshold):  # drop Normal records with many missing values (Normal class only)
    missing_count_per_row = X_df.isna().sum(axis=1)  # number of missing fields per record
    normal_mask = pd.Series(y, index=X_df.index).astype(str).eq("Normal")  # whether the record belongs to the Normal class
    drop_mask = normal_mask & (missing_count_per_row >= threshold)  # drop only Normal records with too many missing fields
    keep_mask = ~drop_mask  # keep all attack records and Normal records with few missing fields
    removed_rows = int(drop_mask.sum())  # number of dropped records
    filtered_X_df = X_df.loc[keep_mask].reset_index(drop=True)  # filter the features with the mask and reset the index
    filtered_y = y[keep_mask.to_numpy()]  # filter the labels in the same way
    return filtered_X_df, filtered_y, missing_count_per_row, removed_rows  # return the filtered data and statistics


class FoldPreprocessor:  # v2: pre-processor fitted on the training folds only (median imputation + categorical vocabulary + StandardScaler)
    """Fitted on the training folds only; applied unchanged to validation folds and the test set.

    Input arrays are the *raw* matrices saved by preprocess_and_save(): numeric columns keep NaN,
    categorical columns hold lossless integer codes of the original strings (no statistics involved).
    """

    def __init__(self, categorical_indices):
        self.categorical_indices = [int(i) for i in categorical_indices]

    def fit(self, X_raw):
        X_raw = np.asarray(X_raw, dtype=np.float64)
        n_cols = X_raw.shape[1]
        self.numeric_indices = [i for i in range(n_cols) if i not in self.categorical_indices]
        num = X_raw[:, self.numeric_indices]
        medians = np.nanmedian(num, axis=0) if num.size else np.array([])
        self.medians = np.where(np.isnan(medians), 0.0, medians)  # columns that are entirely missing are filled with 0 (as in v1)
        self.category_maps = {}  # raw code -> ordered code within the training folds; categories unseen in the training folds map to K (unknown)
        for j in self.categorical_indices:
            known = np.unique(X_raw[:, j])
            self.category_maps[j] = known
        encoded = self.encode(X_raw)
        finite = np.isfinite(num)
        self.integer_numeric = [  # numeric columns with integer values only in the training folds (counts / flags), used to legalise synthetic samples
            idx for k, idx in enumerate(self.numeric_indices)
            if finite[:, k].any() and np.all(np.mod(num[finite[:, k], k], 1.0) == 0)
        ]
        self.col_min = encoded.min(axis=0)
        self.col_max = encoded.max(axis=0)
        self.scaler = StandardScaler().fit(encoded)
        return self

    def encode(self, X_raw):
        X = np.array(X_raw, dtype=np.float64, copy=True)
        if self.numeric_indices:
            num = X[:, self.numeric_indices]
            mask = np.isnan(num)
            num[mask] = np.take(self.medians, np.where(mask)[1])
            X[:, self.numeric_indices] = num
        for j, known in self.category_maps.items():
            pos = np.searchsorted(known, X[:, j])
            pos_clipped = np.clip(pos, 0, len(known) - 1)
            hit = known[pos_clipped] == X[:, j]
            X[:, j] = np.where(hit, pos_clipped, len(known))  # unseen -> K
        return X

    def transform(self, X_raw):
        return self.scaler.transform(self.encode(X_raw)).astype(np.float32)

    def category_cardinality(self, j):
        return len(self.category_maps[j])


def _time_group_split(y, stime, test_size, random_state, window_sec):  # split grouped by capture time window (flows from the same window never span training and test)
    from sklearn.model_selection import StratifiedGroupKFold
    groups = (np.nan_to_num(stime, nan=0.0) // window_sec).astype(np.int64)
    n_splits = int(round(1.0 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    dev_idx, test_idx = next(sgkf.split(np.zeros(len(y)), y, groups))
    return dev_idx, test_idx, groups


def _load_official_split(data_dir):  # read the official UNSW_NB15_training-set / testing-set
    frames = {}
    for part, name in (("dev", OFFICIAL_TRAIN_CSV), ("test", OFFICIAL_TEST_CSV)):
        path = Path(data_dir) / name
        if not path.exists():
            raise FileNotFoundError(f"NIDS_SPLIT=official requires {name} in {data_dir}")
        df = pd.read_csv(path, low_memory=False)
        df.columns = [str(c).strip().lower() for c in df.columns]
        df = df.rename(columns={"label": "Label"})
        frames[part] = df
    return frames


def preprocess_and_save(  # main pre-processing and saving function
    data_dir=".",  # default data folder: current folder
    processed_data_path=DEFAULT_PROCESSED_PATH,  # default pre-processed output file
    merged_csv_path=MERGED_CSV_NAME,  # default merged CSV output file
    task_config_path=DEFAULT_TASK_CONFIG,  # default task configuration file
    force_rebuild_merged=False,  # whether to force rebuilding the merged CSV
    test_size=0.25,  # default test-set fraction
    random_state=42,  # default random seed
):  # end of parameters
    data_dir = Path(data_dir)  # convert the data folder to a Path
    processed_data_path = Path(processed_data_path)  # convert the pre-processed output path to a Path
    merged_csv_path = Path(merged_csv_path)  # convert the merged-file path to a Path
    task_config_path = Path(task_config_path)  # convert the configuration path to a Path
    output_dir = processed_data_path.resolve().parent  # the folder of the pre-processed output holds this run's artefacts
    output_dir.mkdir(parents=True, exist_ok=True)  # make sure the artefact folder exists

    feature_frames = []  # feature chunks
    label_name_frames = []  # label-name chunks
    stime_frames = []  # v2: start time of each flow, used by the time_group split
    original_label_distribution = {}  # original label distribution
    feature_columns = None  # common feature order

    if SPLIT_MODE == "official":  # v2: official training/testing split, read the two official files directly
        official_frames = _load_official_split(data_dir)
        csv_files = []
        official_dev_rows = len(official_frames["dev"])
        chunk_iter = [official_frames["dev"], official_frames["test"]]
    else:
        merged_csv_path, csv_files = merge_csv_files(data_dir, merged_csv_path, force_rebuild=force_rebuild_merged)  # merge the raw CSV files and get the file list
        chunk_iter = pd.read_csv(merged_csv_path, low_memory=False, chunksize=MERGE_CHUNK_SIZE, encoding="utf-8-sig")

    for chunk in chunk_iter:  # read the large merged file in chunks
        chunk.columns = _normalize_columns(chunk.columns)  # normalise the column names of this chunk
        stime_frames.append(pd.to_numeric(chunk["Stime"], errors="coerce").reset_index(drop=True) if "Stime" in chunk.columns else pd.Series(np.nan, index=range(len(chunk))))
        label_series = _prepare_labels(chunk)  # multiclass label names of this chunk
        for key, value in label_series.value_counts().to_dict().items():  # label distribution of this chunk
            original_label_distribution[key] = original_label_distribution.get(key, 0) + int(value)  # accumulate the global original label counts

        features_chunk = _prepare_features(chunk)  # clean the features of this chunk
        if feature_columns is None:  # first valid chunk
            feature_columns = list(features_chunk.columns)  # record the common feature order
        else:  # not the first valid chunk
            features_chunk = features_chunk.reindex(columns=feature_columns)  # align to the common feature order

        feature_frames.append(features_chunk)  # keep the features of this chunk
        label_name_frames.append(label_series.reset_index(drop=True))  # keep the label names of this chunk

    if not feature_frames:  # no valid data was read
        raise ValueError("No data was collected during chunked preprocessing.")  # raise a no-data error

    X_df = pd.concat(feature_frames, axis=0, ignore_index=True)  # concatenate the feature chunks
    label_names = pd.concat(label_name_frames, axis=0, ignore_index=True).astype(str)  # concatenate the label-name chunks
    stime = pd.concat(stime_frames, axis=0, ignore_index=True).to_numpy(dtype=np.float64)
    original_num_samples = int(len(X_df))  # number of samples before row filtering

    missing_count_per_row = X_df.isna().sum(axis=1)
    removed_rows_due_to_missing = 0
    if LEGACY_ROW_FILTER:  # used only to reproduce v1; this filter depends on the label (drops Normal only), off by default in v2
        keep = ~(label_names.eq("Normal") & (missing_count_per_row >= ROW_MISSING_COUNT_THRESHOLD)).to_numpy()
        removed_rows_due_to_missing = int((~keep).sum())
        X_df, label_names, stime = X_df.loc[keep].reset_index(drop=True), label_names[keep].reset_index(drop=True), stime[keep]
    removed_duplicates = 0
    if DEDUP:  # optional: drop exact duplicate records (features + label) before splitting
        dup = pd.concat([X_df, label_names.rename("_label")], axis=1).duplicated().to_numpy()
        removed_duplicates = int(dup.sum())
        X_df, label_names, stime = X_df.loc[~dup].reset_index(drop=True), label_names[~dup].reset_index(drop=True), stime[~dup]
        if SPLIT_MODE == "official":
            raise ValueError("NIDS_DEDUP is not applicable to the official split.")

    if X_df.empty:  # no samples remain after row filtering
        raise ValueError("No samples remain after dropping rows with many missing values.")  # raise a no-samples error

    class_names = _build_class_name_order(label_names)  # stable multiclass class order
    label_to_index = {label: index for index, label in enumerate(class_names)}  # class name -> index
    y = label_names.map(label_to_index).to_numpy(dtype=np.int64)  # encode label names as integer class indices
    full_class_distribution = _distribution_to_dict(y, class_names)  # class distribution of all remaining samples

    X_df = X_df.replace([np.inf, -np.inf], np.nan)  # replace infinite values with NaN again
    categorical_columns = [column for column in X_df.columns if column in CATEGORICAL_FEATURE_COLUMNS]  # categorical feature columns that are kept
    categorical_indices = [list(X_df.columns).index(c) for c in categorical_columns]

    # v2: no statistic is computed here (median, categorical vocabulary, mean/variance). Categorical strings are only losslessly encoded as integers (dictionary look-up);
    # numeric columns keep NaN; imputation, category mapping and standardisation are all fitted by FoldPreprocessor on the training folds (see trainer.py).
    categorical_mappings = {}
    X_raw = np.empty(X_df.shape, dtype=np.float32)
    for j, column in enumerate(X_df.columns):
        if column in CATEGORICAL_FEATURE_COLUMNS:
            values = X_df[column].fillna("missing").astype(str).str.strip().replace({"": "missing", "nan": "missing", "None": "missing"})
            vocab = sorted(values.unique().tolist())
            categorical_mappings[column] = vocab
            X_raw[:, j] = pd.Categorical(values, categories=vocab).codes.astype(np.float32)
        else:
            X_raw[:, j] = X_df[column].to_numpy(dtype=np.float32)

    groups = np.array([], dtype=np.int64)
    if SPLIT_MODE == "official":
        dev_idx, test_idx = np.arange(official_dev_rows), np.arange(official_dev_rows, len(y))
    elif SPLIT_MODE == "time_group":
        dev_idx, test_idx, groups = _time_group_split(y, stime, test_size, random_state, TIME_WINDOW_SEC)
    elif SPLIT_MODE == "stratified":
        dev_idx, test_idx = train_test_split(np.arange(len(y)), test_size=test_size, random_state=random_state, stratify=y)
    else:
        raise ValueError(f"Unknown NIDS_SPLIT: {SPLIT_MODE}")
    dev_idx, test_idx = np.sort(dev_idx), np.sort(test_idx)

    X_train, X_test = X_raw[dev_idx], X_raw[test_idx]  # note: in v2 both are raw, "unfitted" matrices
    y_train, y_test = y[dev_idx], y[test_idx]
    groups_dev = groups[dev_idx] if groups.size else groups
    del X_raw
    train_class_distribution = _distribution_to_dict(y_train, class_names)  # training samples per class
    test_class_distribution = _distribution_to_dict(y_test, class_names)  # test samples per class
    class_distribution_plot_path = output_dir / "train_test_class_distribution.png"  # path of the class-distribution bar chart
    _save_class_distribution_plot(train_class_distribution, test_class_distribution, class_distribution_plot_path)  # save the train/test class-distribution figure with counts

    excel_output_path = output_dir / "preprocessing_stats.xlsx"
    total_samples = int(len(X_df))
    class_stats_rows = []
    for class_name in class_names:
        total_count = int(full_class_distribution.get(class_name, 0))
        train_count = int(train_class_distribution.get(class_name, 0))
        test_count = int(test_class_distribution.get(class_name, 0))
        total_ratio = float(total_count / total_samples) if total_samples else 0.0
        train_ratio = float(train_count / total_samples) if total_samples else 0.0
        test_ratio = float(test_count / total_samples) if total_samples else 0.0
        class_stats_rows.append(
            {
                "class": class_name,
                "total_count": total_count,
                "total_ratio": total_ratio,
                "total_ratio_pct": total_ratio * 100.0,
                "train_count": train_count,
                "train_ratio": train_ratio,
                "train_ratio_pct": train_ratio * 100.0,
                "test_count": test_count,
                "test_ratio": test_ratio,
                "test_ratio_pct": test_ratio * 100.0,
            }
        )
    class_stats_df = pd.DataFrame(class_stats_rows)

    summary_df = pd.DataFrame(
        [
            {"metric": "original_num_samples", "value": int(original_num_samples)},
            {"metric": "removed_rows_due_to_missing", "value": int(removed_rows_due_to_missing)},
            {"metric": "remaining_num_samples", "value": int(len(X_df))},
            {"metric": "num_features", "value": int(X_df.shape[1])},
            {"metric": "train_ratio", "value": float(1.0 - test_size)},
            {"metric": "test_ratio", "value": float(test_size)},
            {"metric": "random_state", "value": int(random_state)},
        ]
    )

    def _export_excel():
        with pd.ExcelWriter(excel_output_path) as writer:
            class_stats_df.to_excel(writer, sheet_name="class_stats", index=False)
            summary_df.to_excel(writer, sheet_name="summary", index=False)

    _write_excel(_export_excel, excel_output_path)

    np.savez_compressed(  # save the pre-processed data in compressed form
        processed_data_path,  # path of the compressed file
        X_dev_raw=X_train,  # v2: raw development-set matrix (training + validation folds), with nothing fitted
        y_train=y_train.astype(np.int64),  # training labels
        X_test_raw=X_test,  # v2: raw test-set matrix; transformed once, by the FoldPreprocessor of the finally selected fold
        y_test=y_test.astype(np.int64),  # test labels
        groups_dev=groups_dev.astype(np.int64),  # time-window ids for the time_group split (for grouped CV within the development set)
        categorical_indices=np.array(categorical_indices, dtype=np.int64),
        feature_names=np.array(X_df.columns, dtype=object),  # feature names used
        class_names=np.array(class_names, dtype=object),  # multiclass class names
    )  # end of compressed write

    joblib.dump(list(X_df.columns), output_dir / "feature_columns.pkl")  # save the list of feature names
    joblib.dump(categorical_mappings, output_dir / "categorical_mappings.pkl")  # save the category mappings

    task_config = {  # task configuration
        "task_type": "multiclass",  # task type: multiclass
        "dataset_name": "UNSW_NB15",  # dataset name
        "label_column": "Label",  # name of the binary label column
        "original_label_column": "attack_cat",  # name of the original attack-category column
        "class_names": class_names,  # class order
        "label_mapping": label_to_index,  # class name -> integer label
        "test_size": test_size,  # test-set fraction
        "random_state": random_state,  # random seed
        "raw_csv_files": [path.name for path in csv_files],  # names of the raw CSV files
        "merged_csv_name": merged_csv_path.name,  # name of the merged file
        "feature_selection_strategy": "official_unsw_nb15_42_features",  # feature-selection strategy
        "categorical_feature_columns": [column for column in X_df.columns if column in CATEGORICAL_FEATURE_COLUMNS],  # categorical features kept
        "row_missing_count_threshold": ROW_MISSING_COUNT_THRESHOLD,  # missing-field threshold used for row filtering
        "original_num_samples": original_num_samples,  # number of samples before row filtering
        "removed_rows_due_to_missing": removed_rows_due_to_missing,  # number of records dropped because of missing values
        "remaining_num_samples": int(len(X_df)),  # number of samples after row filtering
        "row_missing_count_distribution_before_filter": {  # distribution of missing fields per record before filtering
            str(int(key)): int(value) for key, value in missing_count_per_row.value_counts().sort_index().to_dict().items()
        },  # end of missing-value distribution
        "num_samples": int(len(X_df)),  # final number of samples, for downstream compatibility
        "num_features": int(X_df.shape[1]),  # final number of features
        "selected_feature_names": list(X_df.columns),  # final feature names
        "class_distribution": full_class_distribution,  # overall class distribution after row filtering
        "train_class_distribution": train_class_distribution,  # training-set class distribution
        "test_class_distribution": test_class_distribution,  # test-set class distribution
        "class_distribution_plot": class_distribution_plot_path.name,  # file name of the train/test class-distribution figure
        "original_label_distribution": original_label_distribution,  # original attack-category distribution
        "pipeline_version": "v2_leakage_free",
        "split_mode": SPLIT_MODE,
        "time_window_sec": TIME_WINDOW_SEC if SPLIT_MODE == "time_group" else None,
        "legacy_row_filter": LEGACY_ROW_FILTER,
        "dedup": DEDUP,
        "removed_duplicates": removed_duplicates,
        "fitted_statistics_location": "per-fold FoldPreprocessor in trainer.py (training folds only)",
    }  # end of task configuration
    joblib.dump(task_config, task_config_path)  # save the task configuration
    (output_dir / "preprocessing_summary.json").write_text(  # write the pre-processing summary as JSON
        json.dumps(task_config, ensure_ascii=False, indent=2),  # formatted JSON string of the configuration
        encoding="utf-8",  # UTF-8 output
    )  # end of summary write

    print(f"Processed data saved to {processed_data_path.name}")  # report that the pre-processed data were saved
    print(f"Samples before row filtering: {original_num_samples}, removed due to missing: {removed_rows_due_to_missing}, remaining: {len(X_df)}")  # sample counts before and after row filtering
    print(f"Overall class distribution: {full_class_distribution}")  # overall multiclass sample counts
    print(f"Training samples: {len(X_train)}, testing samples: {len(X_test)}")  # numbers of training and test samples
    print(f"Training class distribution: {train_class_distribution}")  # training samples per class
    print(f"Testing class distribution: {test_class_distribution}")  # test samples per class
    print(f"Saved class distribution plot to {class_distribution_plot_path.name}")  # report that the class-distribution figure was saved
    print(f"Selected features: {X_df.shape[1]}")  # number of features kept

    return task_config  # return the task configuration of this run


if __name__ == "__main__":  # when run as a script
    preprocess_and_save()  # run the main pre-processing function
