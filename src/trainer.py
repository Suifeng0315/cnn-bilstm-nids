import numpy as np  # numpy for numerical operations
import pandas as pd  # pandas for reading and processing tables
import json  # json for saving metrics
import os  # operating-system utilities
import random  # random, for fixing seeds
import time  # time, for measuring training time
from pathlib import Path  # Path for path handling
import matplotlib  # matplotlib

matplotlib.use('Agg')  # Set backend to non-interactive
import matplotlib.pyplot as plt  # pyplot
import seaborn as sns  # seaborn for statistical plots
from sklearn.model_selection import StratifiedKFold, train_test_split  # stratified k-fold cross-validation
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_score, recall_score, f1_score  # classification metrics
from sklearn.preprocessing import label_binarize  # multiclass label binarisation
import joblib  # joblib for loading pre-processing objects
import torch  # PyTorch
import torch.nn as nn  # neural-network modules
import torch.optim as optim  # optimisers
from torch.utils.data import TensorDataset, DataLoader  # datasets and data loaders
from torch.amp import autocast, GradScaler

# Import the PyTorch model definition
from model_definition import build_model  # model builder
import copy  # v2: copy candidate best weights (selection-score sensitivity analysis)
from sklearn.model_selection import StratifiedGroupKFold  # v2: grouped cross-validation within the development set for the time_group split
from preprocessing import FoldPreprocessor  # v2: imputation / encoding / standardisation fitted on the training folds only
from augmentation import augment  # v2: within-fold minority-class augmentation (SMOTE/SMOTENC/Borderline/ADASYN/CGAN)

# ---- v2 experiment switches (environment variables); defaults = Baseline of the revised manuscript ----
AUGMENTATION = os.environ.get("NIDS_AUGMENTATION", "none")  # none|smote_raw|smote|smotenc|borderline|adasyn|cgan
AUG_LEVEL = int(os.environ.get("NIDS_AUG_LEVEL", "1"))  # 1|2|3, corresponding to Table 5
LOSS = os.environ.get("NIDS_LOSS", "ce")  # ce|weighted_ce|focal
CLASS_WEIGHT_MODE = os.environ.get("NIDS_CLASS_WEIGHT_MODE", "balanced")  # balanced|sqrt
FOCAL_GAMMA = float(os.environ.get("NIDS_FOCAL_GAMMA", "2.0"))
FEATURE_PERMUTATION = int(os.environ.get("NIDS_FEATURE_PERMUTATION", "0")) == 1  # Q4: ablation with a fixed random permutation of the feature order
DATASET_NAME = os.environ.get("NIDS_DATASET", "UNSW_NB15")

PRIMARY_WEIGHTS = (0.4, 0.3, 0.3)  # (macro-recall, macro-F1, accuracy), as in Equation (1)
# Q10: selection-score sensitivity analysis — training and early stopping are still driven by the primary score; the weight sets below only "shadow"-select checkpoints along the same training trajectory
SELECTION_WEIGHT_SETS = {
    "primary_0.4R_0.3F_0.3A": (0.4, 0.3, 0.3),
    "equal_1/3": (1 / 3, 1 / 3, 1 / 3),
    "recall_heavy_0.6R_0.2F_0.2A": (0.6, 0.2, 0.2),
    "f1_heavy_0.2R_0.6F_0.2A": (0.2, 0.6, 0.2),
    "accuracy_heavy_0.2R_0.2F_0.6A": (0.2, 0.2, 0.6),
    "macro_f1_only": (0.0, 1.0, 0.0),
    "macro_recall_only": (1.0, 0.0, 0.0),
    "accuracy_only": (0.0, 0.0, 1.0),
}


def calculate_selection_score(acc_percent, macro_f1, macro_recall, weights=PRIMARY_WEIGHTS):  # selection score used to choose the best model
    acc = acc_percent / 100.0  # convert accuracy from percent to 0–1 so that it can be weighted together with F1 and recall
    w_r, w_f, w_a = weights
    return w_r * macro_recall + w_f * macro_f1 + w_a * acc


class FocalLoss(nn.Module):  # Q8: multiclass focal loss (Lin et al., 2017), gamma = 2, optional class weights alpha
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, target):
        logp = torch.nn.functional.log_softmax(logits.float(), dim=1)
        logp_t = logp.gather(1, target.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - logp_t.exp()) ** self.gamma) * logp_t
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


def compute_class_weights(y, num_classes, mode="balanced"):  # Q8: weights for class-weighted cross-entropy (computed from training-fold frequencies)
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = len(y) / (num_classes * counts)  # sklearn 'balanced'
    if mode == "sqrt":
        w = np.sqrt(w)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def compute_fpr_metrics(cm, class_names):  # Q3: false-positive-rate metrics
    cm = cm.astype(np.float64)
    total = cm.sum()
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = total - tp - fp - fn
    per_class_fpr = np.divide(fp, fp + tn, out=np.zeros_like(fp), where=(fp + tn) > 0)
    support = cm.sum(axis=1)
    out = {
        "macro_fpr": float(per_class_fpr.mean()),
        "weighted_fpr": float(np.average(per_class_fpr, weights=support)) if support.sum() else None,
        "per_class_fpr": {str(n): float(v) for n, v in zip(class_names, per_class_fpr)},
    }
    if "Normal" in class_names:  # operational false alarms: true normal traffic classified as any attack
        k = list(class_names).index("Normal")
        normal_total = cm[k].sum()
        attack_total = total - normal_total
        out["normal_fpr"] = float((normal_total - cm[k, k]) / normal_total) if normal_total else None
        out["attack_detection_rate"] = float((attack_total - (cm[:, k].sum() - cm[k, k])) / attack_total) if attack_total else None
        out["attack_miss_rate"] = float((cm[:, k].sum() - cm[k, k]) / attack_total) if attack_total else None
    return out


def _predict(model, X_tensor, device, batch_size, use_amp):  # batched inference (shared by the main model and the sensitivity analysis)
    probs_all, preds_all = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X_tensor), batch_size):
            batch_X = X_tensor[i:i + batch_size].to(device, non_blocking=device.type == "cuda")
            with autocast("cuda", enabled=use_amp):
                outputs = model(batch_X)
                probs = torch.nn.functional.softmax(outputs.float(), dim=1)
            probs_all.append(probs.cpu().numpy())
            preds_all.append(probs.argmax(dim=1).cpu().numpy())
    return np.concatenate(probs_all), np.concatenate(preds_all)


def is_better_model(candidate_score, best_score):  # compare two models
    return candidate_score > best_score


def set_seed(seed):  # fix random seeds for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def row_normalize_confusion_matrix(cm):  # row-normalise the confusion matrix, for averaging across runs
    cm = cm.astype(np.float64, copy=False)
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums != 0)


def compute_macro_average_roc(y_true_binarized, y_pred_prob, target_names):  # one-vs-rest macro-average ROC curve for multiclass classification
    per_class_curves = []
    for class_index, class_name in enumerate(target_names):
        class_true = y_true_binarized[:, class_index]
        if np.unique(class_true).size < 2:
            print(f"Class {class_name} has no positive or no negative samples in the test set; skipping its ROC curve.")
            continue
        fpr, tpr, _ = roc_curve(class_true, y_pred_prob[:, class_index])
        roc_auc = auc(fpr, tpr)
        per_class_curves.append(
            {
                "class_name": str(class_name),
                "fpr": fpr,
                "tpr": tpr,
                "auc": float(roc_auc),
            }
        )

    if not per_class_curves:
        return per_class_curves, np.array([], dtype=np.float64), np.array([], dtype=np.float64), None

    all_fpr = np.unique(np.concatenate([curve["fpr"] for curve in per_class_curves]))
    mean_tpr = np.zeros_like(all_fpr)
    for curve in per_class_curves:
        mean_tpr += np.interp(all_fpr, curve["fpr"], curve["tpr"])
    mean_tpr /= len(per_class_curves)
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0
    macro_auc = auc(all_fpr, mean_tpr)
    return per_class_curves, all_fpr, mean_tpr, float(macro_auc)


def apply_plot_style():  # common figure resolution and font settings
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
            "legend.fontsize": 10.5,
            "figure.dpi": 600,
            "savefig.dpi": 600,
        }
    )


def _resolve_device():
    if not torch.cuda.is_available():
        return torch.device("cpu")
    device = torch.device("cuda")
    try:
        probe = torch.tensor([1.0], device=device)
        _ = probe * 2.0
        torch.cuda.synchronize()
        return device
    except Exception as exc:
        print(f"CUDA device detected but not usable, fallback to CPU. Reason: {type(exc).__name__}: {exc}")
        return torch.device("cpu")


def run_kfold_and_test(data_path, test_csv_path=None, seed=None):  # train and test the model
    # Set device
    device = _resolve_device()
    print(f"Using device: {device}")
    print(f"PyTorch: {torch.__version__}, CUDA runtime: {torch.version.cuda}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # load the data
    project_dir = Path(data_path).resolve().parent  # folder of the data file is used as the project folder
    data = np.load(data_path, allow_pickle=True)  # load the pre-processed data
    class_names = data["class_names"].tolist() if "class_names" in data.files else None
    raw_mode = "X_dev_raw" in data.files  # v2: raw matrices + within-fold fitting
    groups_dev = None
    categorical_indices = []
    if raw_mode:
        X_train_split = data["X_dev_raw"]
        y_train_split = data["y_train"]
        X_test_np = data["X_test_raw"]
        y_test_np = data["y_test"]
        categorical_indices = data["categorical_indices"].astype(int).tolist()
        if "groups_dev" in data.files and data["groups_dev"].size:
            groups_dev = data["groups_dev"]
        if FEATURE_PERMUTATION:  # Q4: shuffle the order of the 42 features with a fixed random permutation (same for training, validation and test)
            perm = np.random.default_rng(2026).permutation(X_train_split.shape[1])
            X_train_split, X_test_np = X_train_split[:, perm], X_test_np[:, perm]
            categorical_indices = [int(np.where(perm == j)[0][0]) for j in categorical_indices]
            print(f"Feature order permuted: {perm.tolist()}")
    elif "X_train" in data.files and "y_train" in data.files and "X_test" in data.files and "y_test" in data.files:
        X_train_split = data["X_train"]
        y_train_split = data["y_train"]
        X_test_np = data["X_test"]
        y_test_np = data["y_test"]
    else:
        full_X = data["X"]
        full_y = data["y"]
        X_train_split, X_test_np, y_train_split, y_test_np = train_test_split(
            full_X,
            full_y,
            test_size=0.25,
            random_state=42,
            stratify=full_y,
        )

    print(f"Training samples: {len(X_train_split)}, test samples: {len(X_test_np)}, features: {X_train_split.shape[1]}")

    task_config_path = project_dir / "task_config.pkl"  # task configuration path
    task_config = joblib.load(task_config_path) if task_config_path.exists() else {}  # load the task configuration, or fall back to an empty dict
    seed = int(seed if seed is not None else os.environ.get("NIDS_SEED", task_config.get("random_state", 42)))
    set_seed(seed)
    num_classes = int(task_config.get("num_classes", len(np.unique(y_train_split))))  # number of classes, preferably from the task configuration
    if class_names is None:
        class_names = task_config.get("class_names")
    if class_names is not None and len(class_names) != num_classes:
        class_names = [str(i) for i in range(num_classes)]
    target_names_for_aug = [str(n) for n in (class_names if class_names is not None else range(num_classes))]

    batch_size = int(task_config.get("batch_size", 256))
    epochs = int(task_config.get("epochs", int(os.environ.get("NIDS_EPOCHS", 30))))
    folds = int(task_config.get("kfold_splits", int(os.environ.get("NIDS_FOLDS", 5))))
    early_stopping_patience = int(task_config.get("early_stopping_patience", int(os.environ.get("NIDS_PATIENCE", 6))))
    kfold_random_state = 42  # fixed 5-fold partition, so that all runs use exactly the same training/validation folds

    # 1. Stratified 5-fold cross-validation
    should_train = True  # whether the model needs to be trained
    training_time_sec = 0.0
    final_model_path = project_dir / "final_model.pth"
    final_preprocessor_path = project_dir / "final_preprocessor.pkl"
    best_fold_preprocessor = None  # v2: FoldPreprocessor of the selected fold (used to transform the test set)
    shadow_best = {}  # Q10: "shadow" best model under each weight set {name: (score, fold, epoch, state_dict, fp, val_metrics)}
    augmentation_logs = []
    if final_model_path.exists():  # a model file already exists
        try:  # try to load the existing model
            model = build_model((X_train_split.shape[1], 1), num_classes)  # build the model from the number of input features and classes
            model.load_state_dict(torch.load(final_model_path, map_location=device))  # load the existing parameters
            model = model.to(device)  # move the model to the device
            if raw_mode:
                best_fold_preprocessor = joblib.load(final_preprocessor_path)
            should_train = False  # no retraining needed
            print("Existing model found, skipping training...")  # report that training is skipped
        except (RuntimeError, FileNotFoundError) as e:  # incompatible model architecture
            print(f"Existing model is incompatible with the current multiclass architecture; retraining. Reason: {e}")  # report why the model is retrained

    if should_train:  # the model needs to be trained
        training_start_time = time.perf_counter()
        if groups_dev is not None:  # time_group split: the development set is also grouped by time window, so that the same capture context never spans training and validation folds
            skf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=kfold_random_state)
            fold_iter = skf.split(X_train_split, y_train_split, groups_dev)
        else:
            skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=kfold_random_state)  # stratified 5-fold cross-validator with a fixed partition
            fold_iter = skf.split(X_train_split, y_train_split)
        global_best_score = -1.0  # global best weighted score
        global_best_metrics = (-1.0, -1.0, -1.0)  # global best validation metrics (Acc, Macro F1, Macro Recall)
        global_best_fold = None  # fold of the global best model
        global_best_path = None  # path of the global best model
        fold = 1  # fold counter

        for train_idx, val_idx in fold_iter:  # iterate over the training and validation indices of each fold
            print(f"\nTraining fold {fold}...")  # report the current fold
            X_fold_train, X_fold_val = X_train_split[train_idx], X_train_split[val_idx]  # training and validation features of this fold
            y_fold_train, y_fold_val = y_train_split[train_idx], y_train_split[val_idx]  # training and validation labels of this fold
            fold_preprocessor = None
            if raw_mode:  # v2: imputation medians, categorical vocabulary and StandardScaler are fitted on the training folds only, then applied to the validation fold
                fold_preprocessor = FoldPreprocessor(categorical_indices).fit(X_fold_train)
                X_fold_train = fold_preprocessor.transform(X_fold_train)
                X_fold_val = fold_preprocessor.transform(X_fold_val)
                if AUGMENTATION != "none":  # augmentation is applied only to the (transformed) training folds; the validation fold and the test set are left unchanged
                    X_fold_train, y_fold_train, aug_log = augment(
                        X_fold_train, y_fold_train, AUGMENTATION, AUG_LEVEL, target_names_for_aug,
                        fold_preprocessor, seed=seed * 100 + fold, dataset_name=DATASET_NAME, device=device,
                    )
                    aug_log["fold"] = fold
                    augmentation_logs.append(aug_log)
                    print(f"Fold {fold} augmentation: {aug_log.get('generated')}")

            X_train_tensor = torch.tensor(X_fold_train, dtype=torch.float32)  # training features as a float tensor
            y_train_tensor = torch.tensor(y_fold_train, dtype=torch.long)  # training labels as a long tensor
            X_val_tensor = torch.tensor(X_fold_val, dtype=torch.float32)  # validation features as a float tensor
            y_val_tensor = torch.tensor(y_fold_val, dtype=torch.long)  # validation labels as a long tensor

            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)  # training dataset
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)  # validation dataset

            train_loader = DataLoader(  # training data loader
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
            val_loader = DataLoader(  # validation data loader
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )

            model = build_model((X_train_split.shape[1], 1), num_classes)  # model for this fold
            model = model.to(device)  # move the model to the device

            if LOSS == "weighted_ce":  # Q8: class-weighted cross-entropy (weights from the frequencies in this training fold)
                criterion = nn.CrossEntropyLoss(weight=compute_class_weights(y_fold_train, num_classes, CLASS_WEIGHT_MODE).to(device))
            elif LOSS == "focal":  # Q8: focal loss
                criterion = FocalLoss(gamma=FOCAL_GAMMA).to(device)
            else:
                criterion = nn.CrossEntropyLoss()  # cross-entropy loss
            optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam optimiser
            use_amp = device.type == "cuda" and int(os.environ.get("NIDS_AMP", "0")) == 1
            scaler = GradScaler("cuda", enabled=use_amp)
            best_fold_score = -1.0  # best weighted score in this fold
            best_fold_metrics = (-1.0, -1.0, -1.0)  # best validation metrics in this fold (Acc, Macro F1, Macro Recall)
            epochs_without_improvement = 0  # consecutive epochs without improvement
            best_fold_path = project_dir / f"best_fold_{fold}.pth"  # path of the best model in this fold

            for epoch in range(epochs):  # iterate over epochs
                epoch_start_time = time.time()  # start time of the epoch
                model.train()  # training mode
                running_loss = 0.0  # cumulative loss of the epoch
                correct = 0  # correct predictions in the epoch
                total = 0  # samples in the epoch

                for inputs, labels in train_loader:  # iterate over training batches
                    inputs = inputs.to(device, non_blocking=device.type == "cuda")
                    labels = labels.to(device, non_blocking=device.type == "cuda")

                    optimizer.zero_grad(set_to_none=True)
                    with autocast("cuda", enabled=use_amp):
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                    running_loss += loss.item()  # accumulate the batch loss
                    _, predicted = torch.max(outputs.data, 1)  # predicted class = highest score
                    total += labels.size(0)  # accumulate processed samples
                    correct += (predicted == labels).sum().item()  # accumulate correct predictions

                train_acc = 100 * correct / total  # training accuracy of the epoch

                model.eval()  # evaluation mode for validation
                val_correct = 0  # correct validation predictions
                val_total = 0  # validation samples
                val_preds = []  # predicted validation classes
                val_labels = []  # true validation labels
                with torch.no_grad():  # disable gradients to save memory and time
                    for inputs, labels in val_loader:  # iterate over validation batches
                        inputs = inputs.to(device, non_blocking=device.type == "cuda")
                        labels = labels.to(device, non_blocking=device.type == "cuda")
                        with autocast("cuda", enabled=use_amp):
                            outputs = model(inputs)
                        _, predicted = torch.max(outputs.data, 1)  # predicted validation classes
                        val_total += labels.size(0)  # accumulate validation samples
                        val_correct += (predicted == labels).sum().item()  # accumulate correct validation predictions
                        val_preds.append(predicted.cpu().numpy())  # keep the predicted labels
                        val_labels.append(labels.cpu().numpy())  # keep the true labels

                val_acc = 100 * val_correct / val_total  # validation accuracy of the epoch
                val_pred = np.concatenate(val_preds, axis=0)  # concatenate the predicted validation labels
                val_true = np.concatenate(val_labels, axis=0)  # concatenate the true validation labels
                val_precision = precision_score(val_true, val_pred, average='macro', zero_division=0)  # validation macro precision
                val_recall = recall_score(val_true, val_pred, average='macro', zero_division=0)  # validation macro recall
                val_f1 = f1_score(val_true, val_pred, average='macro', zero_division=0)  # validation macro F1
                current_metrics = (val_acc, val_f1, val_recall)  # validation metrics of the epoch
                current_score = calculate_selection_score(val_acc, val_f1, val_recall)  # weighted selection score of the epoch
                epoch_duration = time.time() - epoch_start_time  # duration of training and validation in this epoch

                if is_better_model(current_score, best_fold_score):  # the weighted score beats the best so far in this fold
                    best_fold_score = current_score  # update the best score in this fold
                    best_fold_metrics = current_metrics  # update the best validation metrics in this fold
                    epochs_without_improvement = 0  # reset the counter of epochs without improvement
                    torch.save(model.state_dict(), best_fold_path)  # save the best parameters of this fold (overwrite)

                    if is_better_model(current_score, global_best_score):  # the weighted score beats the global best so far
                        global_best_score = current_score  # update the global best score
                        global_best_metrics = current_metrics  # update the global best validation metrics
                        global_best_fold = fold  # record the fold of the global best model
                        global_best_path = best_fold_path  # record the path of the global best model
                        torch.save(model.state_dict(), final_model_path)  # save the global best parameters (overwrite)
                        best_fold_preprocessor = fold_preprocessor
                        if fold_preprocessor is not None:
                            joblib.dump(fold_preprocessor, final_preprocessor_path)
                else:  # no improvement over the best so far in this fold
                    epochs_without_improvement += 1  # count epochs without improvement

                for weight_name, weights in SELECTION_WEIGHT_SETS.items():  # Q10: shadow selection (does not affect training or early stopping)
                    shadow_score = calculate_selection_score(val_acc, val_f1, val_recall, weights)
                    if weight_name not in shadow_best or shadow_score > shadow_best[weight_name][0]:
                        shadow_best[weight_name] = (
                            shadow_score, fold, epoch + 1,
                            {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                            fold_preprocessor, {"val_acc": val_acc / 100.0, "val_macro_f1": val_f1, "val_macro_recall": val_recall},
                        )

                print(
                    f"Fold {fold} | Epoch {epoch + 1}/{epochs} | "
                    f"Loss {running_loss/len(train_loader):.4f} | "
                    f"Train Acc {train_acc:.2f}% | "
                    f"Val Acc {val_acc:.2f}% | "
                    f"Val Macro P/R/F1 {val_precision:.4f}/{val_recall:.4f}/{val_f1:.4f} | "
                    f"Score {current_score:.4f} | "
                    f"NoImprove {epochs_without_improvement}/{early_stopping_patience} | "
                    f"Time {epoch_duration:.2f}s"
                )

                if epochs_without_improvement >= early_stopping_patience:  # patience for early stopping reached
                    print(f"Fold {fold}: Early Stopping triggered, best score: {best_fold_score:.4f}, best acc: {best_fold_metrics[0]:.2f}%, best macro-F1: {best_fold_metrics[1]:.4f}, best macro-recall: {best_fold_metrics[2]:.4f}")  # report early stopping of this fold
                    break  # stop training this fold early

            print(f"Fold {fold}: training finished, best score: {best_fold_score:.4f}, best acc: {best_fold_metrics[0]:.2f}%, best macro-F1: {best_fold_metrics[1]:.4f}, best macro-recall: {best_fold_metrics[2]:.4f}")  # summary of the best result in this fold
            fold += 1  # next fold

        if global_best_path is None:  # no best model was saved during training
            raise RuntimeError("No usable best model was produced during training; please check the training procedure.")  # raise an error: the training result is invalid

        print(f"Loading global best model for testing: fold {global_best_fold}, selection score = {global_best_score:.4f}, acc = {global_best_metrics[0]:.2f}%, macro-F1 = {global_best_metrics[1]:.4f}, macro-recall = {global_best_metrics[2]:.4f}")  # report which global best model is loaded
        model = build_model((X_train_split.shape[1], 1), num_classes)  # rebuild the model for testing
        model.load_state_dict(torch.load(final_model_path, map_location=device))  # load the global best parameters
        model = model.to(device)  # move the global best model to the device
        training_time_sec = time.perf_counter() - training_start_time

    # 2. Evaluation on the held-out test set
    print("\n--- Final evaluation on the held-out test set ---")  # report the start of the final test
    if test_csv_path is None:
        if X_test_np is None or y_test_np is None:
            raise TypeError("run_kfold_and_test() missing 1 required positional argument: 'test_csv_path'")
        X_test_raw_for_shadow = X_test_np
        if raw_mode:  # v2: the test set is transformed once, by the frozen pre-processor of the selected fold, and is never used for fitting
            X_test_np = best_fold_preprocessor.transform(X_test_np)
        X_test_tensor = torch.tensor(X_test_np, dtype=torch.float32)
        y_test_true = y_test_np.astype(np.int64)
        target_names = [str(name) for name in (class_names if class_names is not None else [str(i) for i in range(num_classes)])]
    else:
        raise ValueError("This training procedure uses the test set saved during pre-processing; please keep test_csv_path=None.")

    model.eval()  # evaluation mode
    y_pred_probs = []  # predicted probabilities
    y_preds = []  # predicted classes

    test_batch_size = batch_size  # batch size for testing
    use_amp = device.type == "cuda" and int(os.environ.get("NIDS_AMP", "0")) == 1
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_start_time = time.perf_counter()
    with torch.no_grad():  # disable gradients during testing
        for i in range(0, len(X_test_tensor), test_batch_size):  # iterate over test batches
            batch_X = X_test_tensor[i:i+test_batch_size].to(device, non_blocking=device.type == "cuda")
            with autocast("cuda", enabled=use_amp):
                outputs = model(batch_X)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                preds = torch.argmax(probs, dim=1)

            y_pred_probs.append(probs.cpu().numpy())  # keep the predicted probabilities of this batch
            y_preds.append(preds.cpu().numpy())  # keep the predicted labels of this batch
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_time_sec = time.perf_counter() - inference_start_time
    inference_time_ms_per_sample = float(inference_time_sec * 1000.0 / max(len(y_test_true), 1))

    y_pred_prob = np.concatenate(y_pred_probs, axis=0)  # concatenate the predicted probabilities
    y_pred = np.concatenate(y_preds, axis=0)  # concatenate the predicted labels

    labels = np.arange(num_classes)  # class index order
    print(classification_report(y_test_true, y_pred, labels=labels, target_names=target_names, zero_division=0))  # print the test classification report

    print("\n--- Creating the confusion matrix, classification report and ROC curves ---")

    cm = confusion_matrix(y_test_true, y_pred, labels=labels)  # test confusion matrix
    cm_row_normalized = row_normalize_confusion_matrix(cm)  # keep the row-normalised matrix for averaging across runs
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(13, 10.5))  # canvas for the confusion matrix
    sns.heatmap(
        cm,
        ax=ax,
        annot=True,
        fmt='d',
        cmap=sns.blend_palette(["#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"], as_cmap=True),
        xticklabels=target_names,
        yticklabels=target_names,
        linewidths=0.8,
        linecolor="#FFFFFF",
        square=True,
        cbar_kws={"shrink": 0.90, "pad": 0.02},
        annot_kws={"fontsize": 10.5, "color": "#111111"},
    )  # confusion-matrix heat map with counts
    ax.set_title('Confusion Matrix')  # confusion-matrix title
    ax.set_ylabel('True Label', fontweight='normal')  # y-axis label
    ax.set_xlabel('Predicted Label', fontweight='normal')  # x-axis label
    ax.tick_params(axis='x', rotation=35)
    for tick_label in ax.get_xticklabels():
        tick_label.set_horizontalalignment('right')
    ax.tick_params(axis='y', rotation=0)
    plt.tight_layout()  # automatic layout to avoid overlap
    fig.savefig(project_dir / "confusion_matrix.png", bbox_inches="tight")  # save the confusion-matrix figure
    plt.close(fig)  # close the figure to free resources
    np.savez(
        project_dir / "confusion_matrix_data.npz",
        confusion_matrix=cm,
        confusion_matrix_row_normalized=cm_row_normalized,
        labels=labels,
        target_names=np.array(target_names, dtype=object),
    )
    print("Confusion matrix saved to confusion_matrix.png")  # report that the confusion matrix was saved

    report = classification_report(y_test_true, y_pred, labels=labels, target_names=target_names, output_dict=True, zero_division=0)  # classification report as a dict
    report_df = pd.DataFrame(report).transpose()  # classification report as a DataFrame
    report_df.to_csv(project_dir / "classification_report.csv")  # save the classification report as CSV
    print("Classification report saved to classification_report.csv")  # report that the classification report was saved

    y_test_binarized = label_binarize(y_test_true, classes=labels)  # one-vs-rest binarised true labels
    if num_classes == 2 and y_test_binarized.ndim == 2 and y_test_binarized.shape[1] == 1:
        y_test_binarized = np.concatenate([1 - y_test_binarized, y_test_binarized], axis=1)
    per_class_curves, macro_fpr, macro_tpr, macro_curve_auc = compute_macro_average_roc(y_test_binarized, y_pred_prob, target_names)
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(10.6, 8.2))  # canvas for the ROC curves
    valid_curve_count = len(per_class_curves)  # number of ROC curves that can be drawn
    auc_values = [curve["auc"] for curve in per_class_curves]
    color_map = plt.get_cmap("tab10" if len(per_class_curves) <= 10 else "tab20")
    for curve_index, curve in enumerate(per_class_curves):  # draw the one-vs-rest ROC curve of each class
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            color=color_map(curve_index % color_map.N),
            lw=2.3,
            alpha=0.95,
            label=f'{curve["class_name"]} (AUC = {curve["auc"]:0.2f})',
        )

    if valid_curve_count > 0:  # save the figure if at least one ROC curve can be drawn
        ax.plot([0, 1], [0, 1], linestyle='--', color="#6E6E6E", lw=1.6, label="Chance")  # diagonal of a random classifier
        ax.set_xlim([0.0, 1.0])  # x-axis range
        ax.set_ylim([0.0, 1.05])  # y-axis range
        ax.set_xlabel('False Positive Rate', fontweight='normal')  # x-axis label
        ax.set_ylabel('True Positive Rate', fontweight='normal')  # y-axis label
        ax.set_title('Multiclass ROC (One-vs-Rest)')  # ROC figure title
        ax.grid(True, linestyle='--', linewidth=0.7, alpha=0.40, color="#AFAFAF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        legend = ax.legend(loc="lower right", frameon=True, borderpad=0.6, handlelength=2.5)  # legend in the lower right corner
        legend.get_frame().set_facecolor("white")
        legend.get_frame().set_edgecolor("#B8B8B8")
        legend.get_frame().set_linewidth(0.8)
        plt.tight_layout()  # automatic layout of the ROC figure
        fig.savefig(project_dir / "roc_curve.png", bbox_inches="tight")  # save the ROC figure
        np.savez(
            project_dir / "roc_macro_data.npz",
            macro_fpr=macro_fpr,
            macro_tpr=macro_tpr,
            macro_auc=np.array(macro_curve_auc if macro_curve_auc is not None else np.nan, dtype=np.float64),
            valid_class_count=np.array(valid_curve_count, dtype=np.int64),
            target_names=np.array(target_names, dtype=object),
            per_class_names=np.array([curve["class_name"] for curve in per_class_curves], dtype=object),
            per_class_fprs=np.array([curve["fpr"] for curve in per_class_curves], dtype=object),
            per_class_tprs=np.array([curve["tpr"] for curve in per_class_curves], dtype=object),
            per_class_aucs=np.array([curve["auc"] for curve in per_class_curves], dtype=np.float64),
        )
        plt.close(fig)
        print("ROC curves saved to roc_curve.png")  # report that the ROC curves were saved
    else:  # no ROC curve can be drawn: report it
        plt.close(fig)
        np.savez(
            project_dir / "roc_macro_data.npz",
            macro_fpr=np.array([], dtype=np.float64),
            macro_tpr=np.array([], dtype=np.float64),
            macro_auc=np.array(np.nan, dtype=np.float64),
            valid_class_count=np.array(0, dtype=np.int64),
            target_names=np.array(target_names, dtype=object),
            per_class_names=np.array([], dtype=object),
            per_class_fprs=np.array([], dtype=object),
            per_class_tprs=np.array([], dtype=object),
            per_class_aucs=np.array([], dtype=np.float64),
        )
        print("No class in the test set allows an ROC curve to be drawn; roc_curve.png was not created.")
    plt.close()  # close the figure to free resources

    test_accuracy = float((y_pred == y_test_true).mean())
    test_macro_precision = float(precision_score(y_test_true, y_pred, average="macro", zero_division=0))
    test_macro_recall = float(recall_score(y_test_true, y_pred, average="macro", zero_division=0))
    test_macro_f1 = float(f1_score(y_test_true, y_pred, average="macro", zero_division=0))
    test_selection_score = float(calculate_selection_score(test_accuracy * 100.0, test_macro_f1, test_macro_recall))
    test_macro_auc = float(np.mean(auc_values)) if auc_values else None
    num_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    training_time_min = float(training_time_sec / 60.0)

    test_metrics = {
        "seed": int(seed),
        "accuracy": test_accuracy,
        "macro_precision": test_macro_precision,
        "macro_recall": test_macro_recall,
        "macro_f1": test_macro_f1,
        "macro_auc": test_macro_auc,
        "macro_average_roc_auc": macro_curve_auc,
        "selection_score": test_selection_score,
        "num_parameters": num_parameters,
        "training_time_min": training_time_min,
        "inference_time_ms_per_sample": inference_time_ms_per_sample,
        "num_test_samples": int(len(y_test_true)),
    }
    # ---- Q3: false positive rate (FPR) ----
    fpr_metrics = compute_fpr_metrics(cm, target_names)
    per_class_fpr = fpr_metrics.pop("per_class_fpr")
    test_metrics.update(fpr_metrics)
    test_metrics.update({  # run configuration, for checking fairness across experiments (Q12)
        "augmentation": AUGMENTATION, "aug_level": AUG_LEVEL if AUGMENTATION != "none" else 0, "loss": LOSS,
        "feature_permutation": FEATURE_PERMUTATION, "pipeline": "v2" if raw_mode else "legacy",
        "split_mode": task_config.get("split_mode", "stratified"), "selected_fold": global_best_fold if should_train else None,
    })
    per_class_df = report_df.loc[[n for n in target_names if n in report_df.index], ["precision", "recall", "f1-score", "support"]].copy()
    per_class_df["fpr"] = [per_class_fpr[n] for n in per_class_df.index]
    per_class_df.to_csv(project_dir / "per_class_metrics.csv", encoding="utf-8-sig")
    np.savez_compressed(project_dir / "test_predictions.npz", y_true=y_test_true.astype(np.int16), y_pred=y_pred.astype(np.int16))  # Q7: test-set bootstrap CI
    if augmentation_logs:
        (project_dir / "augmentation_log.json").write_text(json.dumps(augmentation_logs, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    # ---- Q10: selection-score weight sensitivity (test performance of the checkpoints selected with different weights along the same training trajectory) ----
    if shadow_best:
        sensitivity = []
        for weight_name, (score, s_fold, s_epoch, state, s_fp, val_m) in shadow_best.items():
            shadow_model = build_model((X_train_split.shape[1], 1), num_classes)
            shadow_model.load_state_dict(state)
            shadow_model = shadow_model.to(device)
            X_shadow = X_test_raw_for_shadow if not raw_mode else s_fp.transform(X_test_raw_for_shadow)
            _, s_pred = _predict(shadow_model, torch.tensor(X_shadow, dtype=torch.float32), device, batch_size, use_amp)
            s_cm = confusion_matrix(y_test_true, s_pred, labels=labels)
            s_fpr = compute_fpr_metrics(s_cm, target_names)
            sensitivity.append({
                "weights": weight_name, "selected_fold": s_fold, "selected_epoch": s_epoch, "val_score": float(score), **val_m,
                "test_accuracy": float((s_pred == y_test_true).mean()),
                "test_macro_precision": float(precision_score(y_test_true, s_pred, average="macro", zero_division=0)),
                "test_macro_recall": float(recall_score(y_test_true, s_pred, average="macro", zero_division=0)),
                "test_macro_f1": float(f1_score(y_test_true, s_pred, average="macro", zero_division=0)),
                "test_normal_fpr": s_fpr.get("normal_fpr"), "test_macro_fpr": s_fpr["macro_fpr"],
            })
        (project_dir / "selection_sensitivity.json").write_text(json.dumps(sensitivity, ensure_ascii=False, indent=2), encoding="utf-8")
    (project_dir / "test_metrics.json").write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
