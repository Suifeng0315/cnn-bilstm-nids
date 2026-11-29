"""Fold-level minority-class augmentation (v2).

All generators run on the *training folds only*, after the fold's FoldPreprocessor has been fitted,
and operate in the scaled feature space used by the classifier. Validation and test data are never
passed to this module.

Methods (env NIDS_AUGMENTATION):
    none        no augmentation
    smote_raw   plain SMOTE on all 42 columns, no post-processing (behaviour of the v1 manuscript)
    smote       plain SMOTE + legalisation (categorical columns copied from the nearest real
                same-class record; integer-valued columns rounded and clipped to the training range)
    smotenc     SMOTENC (categorical columns handled natively) + integer rounding/clipping
    borderline  Borderline-SMOTE-1 + legalisation
    adasyn      ADASYN + legalisation
    cgan        conditional GAN with categorical soft-max heads and discriminator filtering
Level (env NIDS_AUG_LEVEL) selects the target sizes of Table 5.
"""
from __future__ import annotations

import os
import time

import numpy as np

K_NEIGHBORS = 3  # same as the manuscript (k_neighbors = 3)

# Target sizes of Table 5 (per-fold training set). Classes already above target are not touched.
LEVEL_TARGETS = {
    "UNSW_NB15": {
        1: {"Analysis": 8000, "Backdoors": 8000, "Shellcode": 8000, "Worms": 1000},
        2: {"Analysis": 16000, "Backdoors": 16000, "Shellcode": 16000, "Worms": 2000},
        3: {"Analysis": 32000, "Backdoors": 32000, "Shellcode": 32000, "Worms": 4000},
    },
    # External validation (CIC-IDS2017): same tier rule — base 8000 if the class has >= 500 training
    # records, otherwise 1000; doubled at each level.
    "CICIDS2017": None,
}
CICIDS_MINORITY = ["Bot", "WebAttack", "Infiltration", "BruteForce"]


def get_targets(dataset_name, level, class_names, y):
    table = LEVEL_TARGETS.get(dataset_name)
    if table is not None:
        targets = dict(table[int(level)])
    else:
        targets = {}
        for name in CICIDS_MINORITY:
            if name in class_names:
                n = int(np.sum(y == class_names.index(name)))
                base = 8000 if n >= 500 else 1000
                targets[name] = base * (2 ** (int(level) - 1))
    out = {}
    for name, target in targets.items():
        if name not in class_names:
            continue
        idx = class_names.index(name)
        n = int(np.sum(y == idx))
        if 0 < n < target:
            out[idx] = int(target)
    return out


# --------------------------------------------------------------------------------------------
# Legalisation and validity checks
# --------------------------------------------------------------------------------------------
def _scaled_values_of_codes(fp, j):
    k = fp.category_cardinality(j)
    codes = np.arange(k + 1, dtype=np.float64)  # include the "unseen" bucket K
    return (codes - fp.scaler.mean_[j]) / fp.scaler.scale_[j]


def legalise(X_syn, y_syn, X_real, y_real, fp, fix_categorical=True):
    """Make synthetic records structurally valid.

    * categorical columns (proto/service/state): copied from the nearest real record of the same
      class (distance measured on the numeric columns in the scaled space). This is a
      "nearest legal neighbour" rule: the category value always exists in that class.
    * integer-valued numeric columns (packet/byte counts, ct_* counters, binary flags): rounded in
      original units and clipped to the min/max observed in the training folds.
    """
    from sklearn.neighbors import NearestNeighbors

    X_syn = np.array(X_syn, dtype=np.float64, copy=True)
    cat = fp.categorical_indices
    num = fp.numeric_indices
    if fix_categorical and cat:
        for c in np.unique(y_syn):
            ms, mr = y_syn == c, y_real == c
            nn = NearestNeighbors(n_neighbors=1).fit(X_real[mr][:, num])
            _, ind = nn.kneighbors(X_syn[ms][:, num])
            X_syn[np.ix_(np.where(ms)[0], cat)] = X_real[mr][ind[:, 0]][:, cat]
    if num:
        Z = fp.scaler.inverse_transform(X_syn)
        cols = list(fp.integer_numeric)
        if cols:
            Z[:, cols] = np.round(Z[:, cols])
        Z[:, num] = np.clip(Z[:, num], fp.col_min[num], fp.col_max[num])
        X_syn[:, num] = ((Z[:, num] - fp.scaler.mean_[num]) / fp.scaler.scale_[num])
    return X_syn.astype(np.float32)


def validity_report(X_syn, y_syn, X_real, y_real, fp, class_names, tol=1e-3):
    """Counts structurally invalid synthetic records per class (used for Q2/Q6).

    The classifier consumes float32, so integer-ness is checked up to float32 round-off:
    tolerance_j = tol + 4 * eps32 * scale_j * (1 + |x_scaled|).
    """
    Xs64 = np.asarray(X_syn, dtype=np.float64)
    Z = fp.scaler.inverse_transform(Xs64)
    Zr = fp.scaler.inverse_transform(np.asarray(X_real, dtype=np.float64))
    tol_matrix = tol + 4 * np.finfo(np.float32).eps * fp.scaler.scale_[None, :] * (1 + np.abs(Xs64))
    report = {}
    for c in np.unique(y_syn):
        ms, mr = y_syn == c, y_real == c
        zs, zr, tl = Z[ms], Zr[mr], tol_matrix[ms]
        n = int(ms.sum())
        illegal_cat = np.zeros(n, dtype=bool)
        phantom_cat = np.zeros(n, dtype=bool)
        for j in fp.categorical_indices:
            v = zs[:, j]
            non_int = np.abs(v - np.round(v)) > tl[:, j]
            out_vocab = (np.round(v) < 0) | (np.round(v) >= fp.category_cardinality(j))
            illegal_cat |= non_int | out_vocab
            seen_in_class = np.isin(np.round(v), np.unique(np.round(zr[:, j])))
            phantom_cat |= (~non_int) & (~out_vocab) & (~seen_in_class)
        cols = fp.integer_numeric
        non_integer = (np.abs(zs[:, cols] - np.round(zs[:, cols])) > tl[:, cols]).any(axis=1) if cols else np.zeros(n, bool)
        out_range = ((zs < fp.col_min - tl) | (zs > fp.col_max + tl)).any(axis=1)
        report[class_names[int(c)]] = {
            "n_synthetic": n,
            "illegal_categorical_pct": float(illegal_cat.mean() * 100),
            "unseen_in_class_categorical_pct": float(phantom_cat.mean() * 100),
            "non_integer_count_feature_pct": float(non_integer.mean() * 100),
            "out_of_training_range_pct": float(out_range.mean() * 100),
            "any_invalid_pct": float((illegal_cat | non_integer | out_range).mean() * 100),
        }
    return report


# --------------------------------------------------------------------------------------------
# Interpolation-based oversamplers (imbalanced-learn)
# --------------------------------------------------------------------------------------------
def _imblearn_oversample(X, y, method, targets, seed, cat_idx):
    from imblearn.over_sampling import ADASYN, SMOTE, SMOTENC, BorderlineSMOTE

    if method in ("smote", "smote_raw", "smotenc"):
        # SMOTE/SMOTENC only use neighbours from the class being oversampled, so running on the
        # minority subset is exactly equivalent and avoids copying 1.9M rows.
        mask = np.isin(y, list(targets.keys()))
        Xs, ys = X[mask], y[mask]
        if method == "smotenc":
            sampler = SMOTENC(categorical_features=list(cat_idx), k_neighbors=K_NEIGHBORS,
                              sampling_strategy=targets, random_state=seed)
        else:
            sampler = SMOTE(k_neighbors=K_NEIGHBORS, sampling_strategy=targets, random_state=seed)
        Xr, yr = sampler.fit_resample(Xs, ys)
        return Xr[len(Xs):], yr[len(Xs):]
    # Borderline-SMOTE and ADASYN need the full neighbourhood (including majority classes).
    X_new, y_new = [], []
    for c, target in targets.items():  # one class at a time so a failure for one class is isolated
        try:
            if method == "borderline":
                sampler = BorderlineSMOTE(k_neighbors=K_NEIGHBORS, m_neighbors=10, kind="borderline-1",
                                          sampling_strategy={c: target}, random_state=seed)
            elif method == "adasyn":
                sampler = ADASYN(n_neighbors=K_NEIGHBORS, sampling_strategy={c: target}, random_state=seed)
            else:
                raise ValueError(method)
            Xr, yr = sampler.fit_resample(X, y)
            X_new.append(Xr[len(X):])
            y_new.append(yr[len(y):])
        except (RuntimeError, ValueError) as exc:
            print(f"[{method}] class {c}: no samples generated ({exc})")
    if not X_new:
        return np.empty((0, X.shape[1]), np.float32), np.empty(0, y.dtype)
    return np.concatenate(X_new), np.concatenate(y_new)


# --------------------------------------------------------------------------------------------
# CGAN
# --------------------------------------------------------------------------------------------
CGAN_CONFIG = {
    "noise_dim": 64, "label_embedding_dim": 16, "batch_size": 256, "epochs": 200,
    "lr": 2e-4, "beta1": 0.5, "beta2": 0.999, "g_hidden": (256, 512), "d_hidden": (512, 256),
    "d_dropout": 0.3, "leaky_slope": 0.2, "gumbel_tau": 0.5,
    "reference_fraction": 0.2,   # real records per class held out from GAN fitting to calibrate the filter
    "filter_quantile": float(os.environ.get("NIDS_CGAN_FILTER_Q", "0.10")),
    "max_candidate_multiplier": 50,
}


def _build_cgan(n_num, cat_sizes, n_classes, cfg, cat_mask=None):
    import torch
    import torch.nn as nn

    out_dim = n_num + int(sum(cat_sizes))

    class Generator(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_classes, cfg["label_embedding_dim"])
            h1, h2 = cfg["g_hidden"]
            self.net = nn.Sequential(
                nn.Linear(cfg["noise_dim"] + cfg["label_embedding_dim"], h1), nn.BatchNorm1d(h1),
                nn.LeakyReLU(cfg["leaky_slope"]),
                nn.Linear(h1, h2), nn.BatchNorm1d(h2), nn.LeakyReLU(cfg["leaky_slope"]),
                nn.Linear(h2, out_dim),
            )

        def forward(self, z, c, hard=True, tau=0.5):
            raw = self.net(torch.cat([z, self.emb(c)], dim=1))
            parts, start = [raw[:, :n_num]], n_num
            for k in cat_sizes:
                logits = raw[:, start:start + k]
                if cat_mask is not None:  # only categories observed in the conditioning class are allowed
                    logits = logits.masked_fill(~cat_mask[c][:, start - n_num:start - n_num + k], -1e4)
                parts.append(nn.functional.gumbel_softmax(logits, tau=tau, hard=hard))
                start += k
            return torch.cat(parts, dim=1)

    class Discriminator(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_classes, cfg["label_embedding_dim"])
            h1, h2 = cfg["d_hidden"]
            self.net = nn.Sequential(
                nn.Linear(out_dim + cfg["label_embedding_dim"], h1), nn.LeakyReLU(cfg["leaky_slope"]),
                nn.Dropout(cfg["d_dropout"]),
                nn.Linear(h1, h2), nn.LeakyReLU(cfg["leaky_slope"]), nn.Dropout(cfg["d_dropout"]),
                nn.Linear(h2, 1),
            )

        def forward(self, x, c):
            return self.net(torch.cat([x, self.emb(c)], dim=1)).squeeze(1)

    return Generator(), Discriminator()


def cgan_oversample(X, y, targets, fp, seed, device=None, cfg=None, return_artifacts=False):
    """Train one CGAN on the minority records of the training folds and draw filtered samples.

    Filtering rule: for each class c, tau_c is the q-quantile (q = filter_quantile) of the
    discriminator's probability on *held-out real* records of class c (a reference subset not used
    to fit the GAN). A candidate is accepted iff D(x, c) >= tau_c, i.e. it is judged at least as
    realistic as the least realistic 100*q % of genuine records. Candidates are drawn in batches until
    the target is met or max_candidate_multiplier x needed candidates have been drawn; any shortfall
    is filled with the highest-scoring rejected candidates and logged.
    """
    import torch

    cfg = dict(CGAN_CONFIG, **(cfg or {}))
    device = device or torch.device("cpu")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    minority = sorted(targets.keys())
    local = {c: i for i, c in enumerate(minority)}
    mask = np.isin(y, minority)
    Xm, ym = X[mask].astype(np.float32), np.array([local[c] for c in y[mask]])

    cat_idx, num_idx = list(fp.categorical_indices), list(fp.numeric_indices)
    # categorical vocabularies restricted to values observed in the minority classes
    cat_vocab = [np.unique(Xm[:, j]) for j in cat_idx]
    cat_sizes = [len(v) for v in cat_vocab]

    def to_gan(Xa):
        parts = [Xa[:, num_idx]]
        for j, vocab in zip(cat_idx, cat_vocab):
            onehot = (Xa[:, [j]] == vocab[None, :]).astype(np.float32)
            parts.append(onehot)
        return np.concatenate(parts, axis=1).astype(np.float32)

    def from_gan(G):
        out = np.zeros((len(G), X.shape[1]), dtype=np.float32)
        out[:, num_idx] = G[:, :len(num_idx)]
        start = len(num_idx)
        for j, vocab in zip(cat_idx, cat_vocab):
            k = len(vocab)
            out[:, j] = vocab[np.argmax(G[:, start:start + k], axis=1)]
            start += k
        return out

    # reference split (per class) for threshold calibration
    train_mask = np.ones(len(ym), dtype=bool)
    for c in range(len(minority)):
        idx = np.where(ym == c)[0]
        n_ref = max(5, int(round(cfg["reference_fraction"] * len(idx))))
        n_ref = min(n_ref, max(len(idx) - 5, 0))
        train_mask[rng.choice(idx, size=n_ref, replace=False)] = False
    Xg = torch.tensor(to_gan(Xm), device=device)
    yg = torch.tensor(ym, device=device, dtype=torch.long)
    Xg_tr, yg_tr = Xg[torch.tensor(train_mask, device=device)], yg[torch.tensor(train_mask, device=device)]
    Xg_ref, yg_ref = Xg[torch.tensor(~train_mask, device=device)], yg[torch.tensor(~train_mask, device=device)]

    # class-conditional categorical support: mask[c, d] = True if one-hot dimension d occurs in class c
    onehot_all = to_gan(Xm)[:, len(num_idx):]
    cat_mask = torch.tensor(np.stack([onehot_all[ym == c].max(axis=0) > 0 for c in range(len(minority))]), device=device) \
        if cat_idx else None
    G, D = _build_cgan(len(num_idx), cat_sizes, len(minority), cfg, cat_mask=cat_mask)
    G, D = G.to(device), D.to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]))
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]))
    bce = torch.nn.BCEWithLogitsLoss()

    # class-balanced mini-batches so that Worms is not swamped by the larger minority classes
    counts = torch.bincount(yg_tr, minlength=len(minority)).float()
    weights = (1.0 / counts)[yg_tr]
    steps_per_epoch = max(1, int(np.ceil(len(yg_tr) / cfg["batch_size"])))
    t0 = time.perf_counter()
    history = []
    for epoch in range(cfg["epochs"]):
        for _ in range(steps_per_epoch):
            idx = torch.multinomial(weights, cfg["batch_size"], replacement=True)
            xr, cr = Xg_tr[idx], yg_tr[idx]
            z = torch.randn(len(idx), cfg["noise_dim"], device=device)
            xf = G(z, cr, hard=True, tau=cfg["gumbel_tau"])
            d_loss = bce(D(xr, cr), torch.ones(len(idx), device=device)) + \
                bce(D(xf.detach(), cr), torch.zeros(len(idx), device=device))
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()
            g_loss = bce(D(xf, cr), torch.ones(len(idx), device=device))
            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            opt_g.step()
        if (epoch + 1) % 50 == 0:
            history.append({"epoch": epoch + 1, "d_loss": d_loss.item(), "g_loss": g_loss.item()})
    train_time = time.perf_counter() - t0

    G.eval()
    D.eval()
    X_new, y_new, log = [], [], {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                                  "train_time_sec": train_time, "loss_history": history, "classes": {}}
    with torch.no_grad():
        for c_global in minority:
            c = local[c_global]
            needed = targets[c_global] - int(np.sum(y == c_global))
            ref_scores = torch.sigmoid(D(Xg_ref[yg_ref == c], yg_ref[yg_ref == c])).cpu().numpy()
            tau = float(np.quantile(ref_scores, cfg["filter_quantile"])) if cfg["filter_quantile"] > 0 else 0.0
            accepted, rejected, rejected_scores, n_candidates = [], [], [], 0
            batch = max(4 * needed, 1024)
            while sum(len(a) for a in accepted) < needed and n_candidates < cfg["max_candidate_multiplier"] * needed:
                z = torch.randn(batch, cfg["noise_dim"], device=device)
                cc = torch.full((batch,), c, device=device, dtype=torch.long)
                xf = G(z, cc, hard=True, tau=cfg["gumbel_tau"])
                s = torch.sigmoid(D(xf, cc)).cpu().numpy()
                xf = xf.cpu().numpy()
                n_candidates += batch
                accepted.append(xf[s >= tau])
                rejected.append(xf[s < tau])
                rejected_scores.append(s[s < tau])
            acc = np.concatenate(accepted) if accepted else np.empty((0, Xg.shape[1]), np.float32)
            n_accepted_total = len(acc)
            shortfall = max(0, needed - len(acc))
            if shortfall:
                rej, rs = np.concatenate(rejected), np.concatenate(rejected_scores)
                acc = np.concatenate([acc, rej[np.argsort(-rs)[:shortfall]]])
            acc = acc[:needed]
            X_new.append(from_gan(acc))
            y_new.append(np.full(len(acc), c_global, dtype=y.dtype))
            log["classes"][int(c_global)] = {
                "real_train_records_for_gan": int(np.sum(yg_tr.cpu().numpy() == c)),
                "real_reference_records": int(np.sum(yg_ref.cpu().numpy() == c)),
                "threshold_tau": tau,
                "reference_score_median": float(np.median(ref_scores)),
                "needed": int(needed),
                "candidates_generated": int(n_candidates),
                "accepted_by_filter": int(n_accepted_total),
                "rejection_rate_pct": float(100 * (1 - n_accepted_total / max(n_candidates, 1))),
                "shortfall_filled_with_top_rejected": int(shortfall),
            }
    X_new = np.concatenate(X_new) if X_new else np.empty((0, X.shape[1]), np.float32)
    y_new = np.concatenate(y_new) if y_new else np.empty(0, y.dtype)
    # numeric post-processing: integer-valued features rounded/clipped (categoricals already legal)
    X_new = legalise(X_new, y_new, X, y, fp, fix_categorical=False)
    if return_artifacts:
        return X_new, y_new, log, {"G": G, "D": D}
    return X_new, y_new, log


# --------------------------------------------------------------------------------------------
# Entry point used by trainer.py
# --------------------------------------------------------------------------------------------
def augment(X, y, method, level, class_names, fp, seed, dataset_name="UNSW_NB15", device=None):
    method = (method or "none").lower()
    if method == "none":
        return X, y, {"method": "none"}
    targets = get_targets(dataset_name, level, list(class_names), y)
    t0 = time.perf_counter()
    if method == "cgan":
        X_new, y_new, log = cgan_oversample(X, y, targets, fp, seed, device=device)
    else:
        X_new, y_new = _imblearn_oversample(X, y, method, targets, seed, fp.categorical_indices)
        log = {}
        pre = validity_report(X_new, y_new, X, y, fp, list(class_names)) if len(X_new) else {}
        if method in ("smote", "borderline", "adasyn"):
            X_new = legalise(X_new, y_new, X, y, fp, fix_categorical=True)
        elif method == "smotenc":
            X_new = legalise(X_new, y_new, X, y, fp, fix_categorical=False)
        log["validity_before_legalisation"] = pre
    log.update({
        "method": method, "level": int(level), "seed": int(seed),
        "targets": {class_names[c]: t for c, t in targets.items()},
        "generated": {class_names[int(c)]: int(n) for c, n in zip(*np.unique(y_new, return_counts=True))},
        "validity_after": validity_report(X_new, y_new, X, y, fp, list(class_names)) if len(X_new) else {},
        "time_sec": time.perf_counter() - t0,
    })
    X_aug = np.concatenate([X, X_new.astype(X.dtype)], axis=0)
    y_aug = np.concatenate([y, y_new.astype(y.dtype)], axis=0)
    return X_aug, y_aug, log
