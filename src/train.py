"""Model training, threshold tuning, feature-set ablation, selection and calibration."""

from __future__ import annotations

import json
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_curve
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from . import config as C
from . import features as F
from .calibration import brier, calibrate, fit_platt
from .evaluate import best_threshold, confusion_frame, evaluate, majority_baseline

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    from xgboost import XGBClassifier
except Exception as exc:
    raise ImportError(
        "XGBoost could not be loaded. On macOS it needs OpenMP:\n"
        "    brew install libomp\n"
        "then reinstall:  pip install --force-reinstall xgboost"
    ) from exc


def candidates() -> dict[str, dict]:
    seed = C.RANDOM_SEED
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=5000, random_state=seed),
            "scale": True,
            "grid": {"model__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=seed, n_jobs=-1),
            "scale": False,
            "grid": {
                "model__n_estimators": [300, 600],
                "model__max_depth": [2, 3, 5, 10, None],
                "model__min_samples_leaf": [1, 5, 10, 20, 40],
            },
        },
        "Gradient Boosting (XGBoost)": {
            "estimator": XGBClassifier(
                random_state=seed,
                n_jobs=-1,
                tree_method="hist",
                eval_metric="logloss",
                subsample=0.8,
                colsample_bytree=0.8,
            ),
            "scale": False,
            "grid": {
                "model__n_estimators": [200, 500, 800, 1200],
                "model__learning_rate": [0.03, 0.1, 0.2, 0.3],
                "model__max_depth": [2, 3, 5, 7],
            },
        },
    }


def make_pipeline(spec: dict, columns: list[str]) -> ImbPipeline:
    """Preprocess -> SMOTE (training folds only) -> model."""
    steps = [("prep", F.build_preprocessor(columns, scale=spec["scale"]))]
    if C.USE_SMOTE:
        steps.append(("smote", SMOTE(random_state=C.RANDOM_SEED)))
    steps.append(("model", spec["estimator"]))
    return ImbPipeline(steps)


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / name, dpi=200)
    plt.close(fig)


def plot_roc(curves: dict, set_name: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, lw=1.6, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="grey", label="Chance (AUC 0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves on the held-out test set\nfeature set: {set_name}")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, "fig_roc_curves.png")


def plot_confusion(cm: pd.DataFrame, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm.values, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm.values):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=13,
                color="white" if v > cm.values.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Predicted\nunsuccessful", "Predicted\nsuccessful"])
    ax.set_yticks([0, 1], ["Actual\nunsuccessful", "Actual\nsuccessful"])
    ax.set_title(title, fontsize=10)
    _save(fig, "fig_confusion_matrix.png")


def plot_accuracy_paradox(rows: pd.DataFrame, baseline: dict, all_positive: dict) -> None:
    names = ["Always\n'unsuccessful'", "Always\n'successful'"] + [
        m.replace(" (XGBoost)", "\n(XGBoost)") for m in rows["model"]
    ]
    acc = [baseline["accuracy"], all_positive["accuracy"]] + rows["test_accuracy"].tolist()
    f1 = [baseline["f1"], all_positive["f1"]] + rows["test_f1"].tolist()
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(x - 0.2, acc, 0.4, label="Accuracy")
    ax.bar(x + 0.2, f1, 0.4, label="F1-score")
    for i, (a, f) in enumerate(zip(acc, f1)):
        ax.text(i - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, f + 0.01, f"{f:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title("Neither metric alone is enough: the trivial baselines bracket the models\n"
                 "on accuracy and on F1 (test set)", fontsize=9)
    ax.legend(fontsize=8)
    _save(fig, "fig_accuracy_paradox.png")


def plot_calibration(y_true, raw, cal, bins: int = 5) -> None:
    """Reliability diagram on the test set, quantile bins."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for prob, label in ((raw, "Raw model probability"), (cal, "Calibrated (Platt, out-of-fold)")):
        frame = pd.DataFrame({"p": prob, "y": np.asarray(y_true)})
        frame["bin"] = pd.qcut(frame["p"], bins, duplicates="drop")
        g = frame.groupby("bin", observed=True).agg(p=("p", "mean"), y=("y", "mean"))
        ax.plot(g["p"], g["y"], marker="o", label=label)
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="grey", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability (bin)")
    ax.set_ylabel("Observed share successful (bin)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Calibration on the held-out test set", fontsize=10)
    ax.legend(fontsize=8)
    _save(fig, "fig_calibration.png")


def plot_ablation(table: pd.DataFrame, floor: float) -> None:
    models = list(candidates())
    sets = list(F.FEATURE_SETS)
    x, w = np.arange(len(models)), 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for k, s in enumerate(sets):
        sub = table[table["feature_set"] == s].set_index("model").loc[models]
        bars = ax.bar(x + (k - 0.5) * w, sub["cv_f1"], w, yerr=sub["cv_f1_std"],
                      capsize=4, label=s)
        for b, v in zip(bars, sub["cv_f1"]):
            ax.text(b.get_x() + b.get_width() / 2, 0.02, f"{v:.3f}",
                    ha="center", fontsize=8, color="white")
    ax.axhline(floor, ls="--", lw=1, color="grey",
               label=f"always 'successful' F1 = {floor:.3f}")
    ax.set_xticks(x, models, fontsize=8)
    ax.set_ylim(0, 0.5)
    ax.set_ylabel("Out-of-fold F1, training set (bars: ±1 fold s.d.)")
    ax.set_title("Feature-set ablation: seller history adds less than the fold-to-fold noise",
                 fontsize=9)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    _save(fig, "fig_ablation.png")


def run() -> pd.DataFrame:
    df = pd.read_parquet(C.PRODUCT_TABLE)
    y_all = df[F.TARGET].astype(int)
    print(f"Loaded {len(df):,} products | positive rate {100 * y_all.mean():.2f}%")

    idx_tr, idx_te = train_test_split(
        df.index, test_size=C.TEST_SIZE, stratify=y_all, random_state=C.RANDOM_SEED
    )
    split = {
        "train": df.loc[idx_tr, "product_id"].tolist(),
        "test": df.loc[idx_te, "product_id"].tolist(),
    }
    (C.DATA_PROCESSED / "split.json").write_text(json.dumps(split))
    print(f"Train {len(idx_tr):,} | Test {len(idx_te):,}  (stratified, saved to split.json)\n")

    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_SEED)
    cv_oof = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_SEED + 1)

    rows, fitted = [], {}
    for set_name, cols in F.FEATURE_SETS.items():
        X, y = F.split_xy(df, set_name)
        X_tr, X_te, y_tr, y_te = X.loc[idx_tr], X.loc[idx_te], y.loc[idx_tr], y.loc[idx_te]
        print(f"=== Feature set: {set_name}  ({len(cols)} inputs) ===")

        for name, spec in candidates().items():
            search = GridSearchCV(
                make_pipeline(spec, cols), spec["grid"],
                scoring=C.SCORING, cv=cv, n_jobs=-1, refit=True,
            )
            search.fit(X_tr, y_tr)

            oof = cross_val_predict(
                clone(search.best_estimator_), X_tr, y_tr,
                cv=cv_oof, method="predict_proba", n_jobs=-1,
            )[:, 1]
            thr = best_threshold(y_tr, oof)[0] if C.TUNE_THRESHOLD else 0.5
            cv_scores = evaluate(y_tr, oof, thr)
            fold_f1 = [
                f1_score(y_tr.iloc[va], (oof[va] >= thr).astype(int), zero_division=0)
                for _, va in cv_oof.split(X_tr, y_tr)
            ]

            test_prob = search.predict_proba(X_te)[:, 1]
            test_scores = evaluate(y_te, test_prob, thr)
            test_default = evaluate(y_te, test_prob, 0.5)

            rows.append({
                "feature_set": set_name,
                "model": name,
                "threshold": thr,
                "cv_f1": cv_scores["f1"],
                "cv_f1_std": round(float(np.std(fold_f1)), 4),
                "cv_mcc": cv_scores["mcc"],
                "cv_roc_auc": cv_scores["roc_auc"],
                **{f"test_{k}": v for k, v in test_scores.items()},
                "test_f1_at_0.5": test_default["f1"],
                "best_params": json.dumps(
                    {k.replace("model__", ""): v for k, v in search.best_params_.items()}
                ),
            })
            fitted[(set_name, name)] = (search.best_estimator_, thr, test_prob, oof)
            print(f"  {name:28s} CV F1 {cv_scores['f1']:.4f} @thr {thr:.2f} | "
                  f"test F1 {test_scores['f1']:.4f}  MCC {test_scores['mcc']:.4f}  "
                  f"AUC {test_scores['roc_auc']:.4f}")
        print()

    results = pd.DataFrame(rows)
    results.to_csv(C.METRICS_DIR / "model_comparison.csv", index=False)

    ablation = (
        results.sort_values("cv_f1", ascending=False)
        .groupby("feature_set", as_index=False)
        .first()[["feature_set", "model", "cv_f1", "cv_mcc", "cv_roc_auc"]]
    )
    ablation.to_csv(C.METRICS_DIR / "ablation.csv", index=False)
    p_tr = y_all.loc[idx_tr].mean()
    plot_ablation(results, floor=2 * p_tr / (1 + p_tr))

    best_by_set = results.sort_values("cv_f1", ascending=False).groupby("feature_set").first()
    p, ps = best_by_set.loc["product"], best_by_set.loc["product+seller"]
    gain = ps["cv_f1"] - p["cv_f1"]
    if C.FORCE_FEATURE_SET is not None:
        chosen_set = C.FORCE_FEATURE_SET
    elif C.ABLATION_RULE == "seller_only_if_beyond_sd":
        chosen_set = "product+seller" if gain > p["cv_f1_std"] else "product"
    else:
        chosen_set = None
    if chosen_set:
        print(f"\nFeature set: seller history changes the best out-of-fold F1 by {gain:+.4f} "
              f"(fold s.d. {p['cv_f1_std']:.4f}) -> '{chosen_set}'.")
    feature_set_decision = {"gain_f1": round(float(gain), 4),
                            "fold_sd": round(float(p["cv_f1_std"]), 4),
                            "chosen": chosen_set or "by selection rule"}

    pool = results if chosen_set is None else results[results["feature_set"] == chosen_set]
    top = pool.sort_values(["cv_f1", "cv_mcc"], ascending=False).iloc[0]
    if C.SELECTION_RULE == "f1_within_sd_then_mcc":
        tied = pool[pool["cv_f1"] >= top["cv_f1"] - top["cv_f1_std"]]
        best_row = tied.sort_values(["cv_mcc", "cv_f1"], ascending=False).iloc[0]
        print(f"\nSelection: best out-of-fold F1 {top['cv_f1']:.4f} ± {top['cv_f1_std']:.4f}; "
              f"{len(tied)} of {len(pool)} candidates tied within one s.d.; highest MCC among them wins.")
    else:
        best_row = top
    best_set, best_name = best_row["feature_set"], best_row["model"]
    pipeline, thr, test_prob, best_oof = fitted[(best_set, best_name)]

    y_te = y_all.loc[idx_te]
    baseline = majority_baseline(y_te)
    all_positive = evaluate(y_te, np.ones(len(y_te)), 0.5)
    cm = confusion_frame(y_te, test_prob, thr)

    print("Ablation (out-of-fold, training set):")
    print(ablation.to_string(index=False))
    print(f"\nSelected on cross-validation: {best_name}  |  feature set: {best_set}  "
          f"|  threshold {thr:.2f}")
    print(f"Held-out test, scored once: F1 {best_row['test_f1']:.4f}  "
          f"MCC {best_row['test_mcc']:.4f}  ROC-AUC {best_row['test_roc_auc']:.4f}  "
          f"precision {best_row['test_precision']:.4f}  recall {best_row['test_recall']:.4f}")
    print(f"Always 'unsuccessful':      accuracy {baseline['accuracy']:.4f}, F1 0.0000")
    print(f"Always 'successful':        accuracy {all_positive['accuracy']:.4f}, "
          f"F1 {all_positive['f1']:.4f}  <- F1 floor")
    print("\nConfusion matrix (test, tuned threshold):")
    print(cm.to_string())

    same_set = results[results["feature_set"] == best_set]
    curves = {}
    for name in same_set["model"]:
        prob = fitted[(best_set, name)][2]
        fpr, tpr, _ = roc_curve(y_te, prob)
        curves[name] = (fpr, tpr, float(same_set.loc[same_set.model == name, "test_roc_auc"].iloc[0]))
    plot_roc(curves, best_set)
    plot_confusion(cm, f"{best_name}\nfeature set '{best_set}', threshold {thr:.2f}, test set")
    plot_accuracy_paradox(same_set, baseline, all_positive)

    y_tr = y_all.loc[idx_tr]
    cal = fit_platt(best_oof, y_tr)
    test_cal = calibrate(test_prob, cal)
    calib = {
        "method": "Platt scaling on out-of-fold training predictions",
        "a": cal["a"], "b": cal["b"],
        "brier_raw_test": round(brier(y_te, test_prob), 4),
        "brier_calibrated_test": round(brier(y_te, test_cal), 4),
        "brier_base_rate_test": round(brier(y_te, np.full(len(y_te), y_tr.mean())), 4),
        "mean_raw_test": round(float(np.mean(test_prob)), 4),
        "mean_calibrated_test": round(float(np.mean(test_cal)), 4),
        "calibrated_range_test": [round(float(test_cal.min()), 4), round(float(test_cal.max()), 4)],
        "test_positive_rate": round(float(y_te.mean()), 4),
    }
    plot_calibration(y_te, test_prob, test_cal)
    print(f"\nCalibration: Brier raw {calib['brier_raw_test']} -> calibrated "
          f"{calib['brier_calibrated_test']} (always-base-rate {calib['brier_base_rate_test']}); "
          f"mean probability {calib['mean_raw_test']} -> {calib['mean_calibrated_test']} "
          f"vs actual {calib['test_positive_rate']}")

    X_tr_best = df.loc[idx_tr, F.FEATURE_SETS[best_set]]
    numeric_cols = [c for c in F.FEATURE_SETS[best_set] if c not in F.CATEGORICAL]
    reference = {
        "base_rate": float(y_tr.mean()),
        "medians": {c: float(X_tr_best[c].median()) for c in numeric_cols},
        "categories": X_tr_best["product_category_name_english"]
        .value_counts().index.tolist(),
        "n_train": int(len(idx_tr)),
        "test_roc_auc": float(best_row["test_roc_auc"]),
    }

    bundle = {
        "pipeline": pipeline,
        "threshold": thr,
        "model_name": best_name,
        "feature_set": best_set,
        "features": F.FEATURE_SETS[best_set],
        "calibration": cal,
        "reference": reference,
    }
    joblib.dump(bundle, C.MODELS_DIR / "best_model.joblib")
    (C.METRICS_DIR / "selected_model.json").write_text(json.dumps({
        "model": best_name,
        "feature_set": best_set,
        "threshold": thr,
        "selected_on": "feature set by ablation (seller history kept only if it adds more than "
                       "one fold s.d. of F1); model by out-of-fold F1, ties within one s.d. "
                       "broken on out-of-fold MCC; training set only",
        "feature_set_decision": feature_set_decision,
        "cv": {k: float(best_row[f"cv_{k}"]) for k in ("f1", "mcc", "roc_auc")},
        "test": {k: float(best_row[f"test_{k}"]) for k in
                 ("f1", "mcc", "roc_auc", "precision", "recall", "accuracy")},
        "majority_baseline": baseline,
        "all_positive_baseline": all_positive,
        "confusion_matrix": cm.values.tolist(),
        "calibration": calib,
    }, indent=2))

    print("\nSaved models/best_model.joblib")
    print("Saved reports/metrics/: model_comparison.csv, ablation.csv, selected_model.json")
    print("Saved reports/figures/: fig_roc_curves, fig_confusion_matrix, "
          "fig_accuracy_paradox, fig_ablation")
    return results


if __name__ == "__main__":
    run()
