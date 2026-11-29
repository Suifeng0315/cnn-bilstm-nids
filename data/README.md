# Data

The datasets are **not redistributed** in this repository. They are large, and each is subject to
the terms of its provider. Download them from the original sources and place them as described below.

By default the code reads raw files from `data/raw/` and writes intermediate files to
`data/processed/`. These locations can be changed with the environment variables `NIDS_DATA_DIR`
and `NIDS_PROCESSED_DIR`.

## Expected layout

```
data/
├── raw/
│   ├── UNSW-NB15_1.csv                  # required  (main experiments)
│   ├── UNSW-NB15_2.csv                  # required
│   ├── UNSW-NB15_3.csv                  # required
│   ├── UNSW-NB15_4.csv                  # required
│   ├── UNSW_NB15_training-set.csv       # optional  (official-split arms only)
│   ├── UNSW_NB15_testing-set.csv        # optional  (official-split arms only)
│   └── MachineLearningCVE/              # optional  (CIC-IDS2017 external validation only)
│       ├── Monday-WorkingHours.pcap_ISCX.csv
│       └── ... (all eight CSV files)
└── processed/
    └── unsw_nb15_merged.csv             # created automatically on the first run
```

Run `python src/run_all.py --check` to verify that the files are found.

## UNSW-NB15

- Source: <https://research.unsw.edu.au/projects/unsw-nb15-dataset>
- Files used: the four raw CSV files `UNSW-NB15_1.csv` to `UNSW-NB15_4.csv` (about 2.54 million
  records). The official partition files `UNSW_NB15_training-set.csv` and
  `UNSW_NB15_testing-set.csv` are only needed for the official-split arms.

**Important: header row.** The code reads the column names from the first line of
`UNSW-NB15_1.csv`, and reads files 2–4 as having no header. If your copy of `UNSW-NB15_1.csv`
starts directly with data, add the following line as its first line. These are the 49 feature names
listed in the dataset's feature-description file, in order:

```
srcip,sport,dstip,dsport,proto,state,dur,sbytes,dbytes,sttl,dttl,sloss,dloss,service,Sload,Dload,Spkts,Dpkts,swin,dwin,stcpb,dtcpb,smeansz,dmeansz,trans_depth,res_bdy_len,Sjit,Djit,Stime,Ltime,Sintpkt,Dintpkt,tcprtt,synack,ackdat,is_sm_ips_ports,ct_state_ttl,ct_flw_http_mthd,is_ftp_login,ct_ftp_cmd,ct_srv_src,ct_srv_dst,ct_dst_ltm,ct_src_ ltm,ct_src_dport_ltm,ct_dst_sport_ltm,ct_dst_src_ltm,attack_cat,Label
```

(The space in `ct_src_ ltm` matches the original description file. The code corrects it to
`ct_src_ltm`.)

Do not place any other file whose name starts with `UNSW-NB15_` in `data/raw/`. The code collects
all files matching `UNSW-NB15_*.csv`, and `--check` expects exactly four.

What the code does with these files:

- merges the four files and maps the raw field names to the 42 features of the official sets
- uses `attack_cat` as the class label (10 classes: Normal plus nine attack categories) and
  unifies `Backdoor` → `Backdoors`
- removes `srcip`, `sport`, `dstip`, `dsport`, `Stime` and `Ltime` from the features. `Stime` is
  kept internally only for the time-window split.

## CIC-IDS2017

- Source: <https://www.unb.ca/cic/datasets/ids-2017.html>
- Files used: the eight CSV files of the *MachineLearningCVE* (MachineLearningCSV) release, placed
  in `data/raw/MachineLearningCVE/`, or in any folder passed with `--cic-dir` or `NIDS_CIC_DIR`
- Labels are grouped into 8 classes: Normal, DoS, DDoS, PortScan, BruteForce, WebAttack, Bot and
  Infiltration. *Heartbleed* (11 records) is dropped because it cannot populate five
  cross-validation folds.
- Identifier and port fields are removed, and infinite values are treated as missing.

## Dataset citations

- N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection
  systems (UNSW-NB15 network data set)," *Military Communications and Information Systems
  Conference (MilCIS)*, 2015.
- I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward generating a new intrusion detection
  dataset and intrusion traffic characterization," *Proc. 4th International Conference on
  Information Systems Security and Privacy (ICISSP)*, 2018.
