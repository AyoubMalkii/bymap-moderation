"""Full, reproducible evaluation.

    python scripts/evaluate.py

Every choice is made on the TRAIN split only; the test split is used once.

1. Grouped hold-out split, about 75/25 (seed 42): the FR, Arabic-script and
   Arabizi versions of the same message always land on the same side.
2. On train, grouped 5-fold CV: choose the regularisation (alpha), then the two
   cascade thresholds (review_threshold, block_threshold).
3. Test-set metrics for: rules only, model only, full cascade. Macro F1 overall
   and per script, false-positive rate on "acceptable" per script, confusion
   matrix, review rate.
4. Robustness: grouped 5-fold CV on all 240 texts, plus an UNgrouped repeated
   CV kept only to show how much a naive split would overstate the scores.
5. Writes results/metrics.json, results/*.png, results/errors.md,
   results/test_predictions.csv, artifacts/model.joblib, artifacts/config.json.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from moderation import model as model_lib  # noqa: E402
from moderation.cascade import Moderator  # noqa: E402
from moderation.data import SEED, groups, load_dataset, split  # noqa: E402
from moderation.model import LABELS  # noqa: E402

RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"
SCRIPTS = ["fr", "ar", "arabizi"]
ALPHAS = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
THRESHOLDS = [round(float(x), 2) for x in np.arange(0.25, 0.91, 0.05)]
TARGET_AUTO_ACCURACY = 0.95   # quality bar for posts decided without a human
TARGET_AUTO_FPR = 0.05        # at most 5% of legitimate posts removed without a human


# ---------------------------------------------------------------- helpers
def strata(df: pd.DataFrame) -> pd.Series:
    return df["label"] + "|" + df["script"]


def fit(df: pd.DataFrame, alpha: float):
    return model_lib.build_pipeline(SEED, alpha).fit(df["text"], df["label"])


def run(df: pd.DataFrame, moderator: Moderator) -> pd.DataFrame:
    out = pd.DataFrame([moderator.moderate(t).to_dict() for t in df["text"]], index=df.index)
    return df.assign(pred=out["label"], score=out["score"], step=out["step"],
                     needs_review=out["needs_review"], reason=out["reason"])


def rules_only(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline: a rule decides, otherwise 'acceptable' (nothing goes to review)."""
    res = run(df, Moderator(None))
    res.loc[res["step"] != "rules", "pred"] = "acceptable"
    res["needs_review"] = False
    return res


def macro_f1(res: pd.DataFrame) -> float:
    return f1_score(res["label"], res["pred"], labels=LABELS, average="macro", zero_division=0)


def fpr(res: pd.DataFrame) -> float:
    """Share of legitimate posts given a non-acceptable label (reviewed or not)."""
    acc = res[res["label"] == "acceptable"]
    return float((acc["pred"] != "acceptable").mean()) if len(acc) else float("nan")


def fpr_auto(res: pd.DataFrame) -> float:
    """Share of legitimate posts REMOVED WITHOUT a human looking at them."""
    acc = res[res["label"] == "acceptable"]
    if not len(acc):
        return float("nan")
    return float(((acc["pred"] != "acceptable") & ~acc["needs_review"]).mean())


def metrics(res: pd.DataFrame) -> dict:
    r4 = lambda x: round(float(x), 4)  # noqa: E731
    out = {
        "n": int(len(res)),
        "macro_f1": r4(macro_f1(res)),
        "fpr_acceptable": r4(fpr(res)),
        "fpr_acceptable_auto": r4(fpr_auto(res)),
        "per_class_f1": dict(zip(LABELS, map(r4, f1_score(res["label"], res["pred"], labels=LABELS,
                                                         average=None, zero_division=0)))),
        "per_script": {s: {"n": int((res["script"] == s).sum()),
                           "macro_f1": r4(macro_f1(res[res["script"] == s])),
                           "fpr_acceptable": r4(fpr(res[res["script"] == s])),
                           "fpr_acceptable_auto": r4(fpr_auto(res[res["script"] == s]))}
                       for s in SCRIPTS},
        "review_rate": r4(res["needs_review"].mean()),
    }
    if "step" in res:
        out["steps"] = {k: int(v) for k, v in res["step"].value_counts().items()}
    auto = res[~res["needs_review"]]
    if len(auto):
        out["auto_decided"] = {"n": int(len(auto)), "accuracy": r4((auto["label"] == auto["pred"]).mean()),
                               "macro_f1": r4(macro_f1(auto))}
    return out


# ---------------------------------------------------------------- choices made on train only
def train_folds(train: pd.DataFrame, alpha: float):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr_idx, va_idx in sgkf.split(train, train["label"], groups(train)):
        yield train.iloc[va_idx], fit(train.iloc[tr_idx], alpha)


def choose_alpha(train: pd.DataFrame) -> tuple[float, dict]:
    """Regularisation chosen by CV log-loss, not F1.

    The cascade acts on the predicted probabilities (review / block thresholds),
    so what matters is how trustworthy they are; log-loss measures exactly that.
    Macro F1 is reported next to it: it is almost flat across alphas here.
    """
    scores = {}
    for a in ALPHAS:
        ll, f1s = [], []
        for va, p in train_folds(train, a):
            ll.append(log_loss(va["label"], p.predict_proba(va["text"]), labels=list(p.classes_)))
            f1s.append(f1_score(va["label"], p.predict(va["text"]), labels=LABELS, average="macro"))
        scores[a] = {"log_loss": round(float(np.mean(ll)), 4), "macro_f1": round(float(np.mean(f1s)), 4)}
    return min(scores, key=lambda a: scores[a]["log_loss"]), scores


def choose_thresholds(train: pd.DataFrame, alpha: float) -> tuple[dict, list[dict]]:
    """Grid over (review, block). Keep pairs meeting both targets, take the lowest review rate."""
    folds = list(train_folds(train, alpha))
    table = []
    for t, b in itertools.product(THRESHOLDS, THRESHOLDS):
        if b < t:
            continue
        res = pd.concat([run(va, Moderator(p, review_threshold=t, block_threshold=b)) for va, p in folds])
        auto = res[~res["needs_review"]]
        table.append({"review_threshold": t, "block_threshold": b,
                      "review_rate": round(float(res["needs_review"].mean()), 4),
                      "auto_accuracy": round(float((auto["label"] == auto["pred"]).mean()), 4) if len(auto) else None,
                      "fpr_acceptable_auto": round(fpr_auto(res), 4)})
    ok = [r for r in table if r["auto_accuracy"] is not None
          and r["auto_accuracy"] >= TARGET_AUTO_ACCURACY and r["fpr_acceptable_auto"] <= TARGET_AUTO_FPR]
    pool = ok or table
    best = min(pool, key=lambda r: (r["review_rate"], -r["auto_accuracy"]))
    return best, table


# ---------------------------------------------------------------- robustness
def cv_scores(df: pd.DataFrame, splitter, alpha: float, thr: dict, use_groups: bool) -> dict:
    model_f1, cascade_f1, cascade_fpr_auto, review = [], [], [], []
    args = (df, df["label"], groups(df)) if use_groups else (df, strata(df))
    for tr_idx, te_idx in splitter.split(*args):
        tr, te = df.iloc[tr_idx], df.iloc[te_idx]
        p = fit(tr, alpha)
        m = run(te, Moderator(p, review_threshold=0.0, use_rules=False))
        c = run(te, Moderator(p, review_threshold=thr["review_threshold"], block_threshold=thr["block_threshold"]))
        model_f1.append(macro_f1(m))
        cascade_f1.append(macro_f1(c))
        cascade_fpr_auto.append(fpr_auto(c))
        review.append(c["needs_review"].mean())
    ms = lambda xs: {"mean": round(float(np.mean(xs)), 4), "std": round(float(np.std(xs)), 4)}  # noqa: E731
    return {"folds": len(model_f1), "model_only_macro_f1": ms(model_f1), "cascade_macro_f1": ms(cascade_f1),
            "cascade_fpr_acceptable_auto": ms(cascade_fpr_auto), "cascade_review_rate": ms(review)}


# ---------------------------------------------------------------- outputs
def plot_confusion(res: pd.DataFrame, path: Path, title: str) -> list[list[int]]:
    cm = confusion_matrix(res["label"], res["pred"], labels=LABELS)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=30, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title)
    for i, j in itertools.product(range(len(LABELS)), repeat=2):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm.tolist()


def plot_per_script(rep: dict, path: Path) -> None:
    systems = ["rules_only", "model_only", "cascade"]
    x = np.arange(len(SCRIPTS))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, s in enumerate(systems):
        axes[0].bar(x + (k - 1) * 0.27, [rep[s]["per_script"][sc]["macro_f1"] for sc in SCRIPTS], 0.27, label=s)
        axes[1].bar(x + (k - 1) * 0.27, [rep[s]["per_script"][sc]["fpr_acceptable_auto"] for sc in SCRIPTS], 0.27, label=s)
    axes[0].set_title("Macro F1 per script (test)")
    axes[1].set_title("Legit posts removed without review (test)")
    for ax in axes:
        ax.set_xticks(x, SCRIPTS)
        ax.set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_errors(test_res: pd.DataFrame, oof_res: pd.DataFrame, path: Path) -> None:
    lines = ["# Error list (generated by `scripts/evaluate.py`)", "",
             "The analysis of these errors is in `docs/report.md`, section 5.", ""]
    for name, res in [("Held-out test set, cascade", test_res),
                      ("Out-of-fold predictions on all 240 texts, cascade (grouped 5-fold CV)", oof_res)]:
        err = res[res["label"] != res["pred"]]
        lines += [f"## {name}: {len(err)} errors out of {len(res)}", "",
                  "| id | script | gold | predicted | step | score | text |", "|---|---|---|---|---|---|---|"]
        for _, r in err.iterrows():
            lines.append(f"| {r['id']} | {r['script']} | {r['label']} | {r['pred']} | {r['step']} | "
                         f"{r['score']:.2f} | {r['text'].replace('|', '/')} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    df = load_dataset()
    train, test = split(df)

    alpha, alpha_scores = choose_alpha(train)
    thr, thr_table = choose_thresholds(train, alpha)
    thr = {k: float(v) for k, v in thr.items()}
    config = {"alpha": alpha, "review_threshold": thr["review_threshold"], "block_threshold": thr["block_threshold"]}
    (ARTIFACTS / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    pipe = fit(train, alpha)
    model_lib.save(pipe)
    cascade = Moderator(pipe, review_threshold=thr["review_threshold"], block_threshold=thr["block_threshold"])

    res = {"rules_only": rules_only(test),
           "model_only": run(test, Moderator(pipe, review_threshold=0.0, use_rules=False)),
           "cascade": run(test, cascade)}

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = pd.concat([run(df.iloc[te], Moderator(fit(df.iloc[tr], alpha), review_threshold=thr["review_threshold"],
                                                block_threshold=thr["block_threshold"]))
                     for tr, te in sgkf.split(df, df["label"], groups(df))]).sort_index()

    fired = run(train, Moderator(None))
    fired = fired[fired["step"] == "rules"]

    report = {
        "seed": SEED,
        "dataset": {"n": int(len(df)), "train": int(len(train)), "test": int(len(test)),
                    "by_class": df["label"].value_counts().to_dict(), "by_script": df["script"].value_counts().to_dict()},
        "choices_on_train_cv": {
            "alpha": {"chosen": alpha, "rule": "lowest CV log-loss", "scores": {str(k): v for k, v in alpha_scores.items()}},
            "thresholds": {"chosen": thr, "targets": {"auto_accuracy_min": TARGET_AUTO_ACCURACY,
                                                     "fpr_acceptable_auto_max": TARGET_AUTO_FPR},
                           "rule": "lowest review rate among (review, block) pairs meeting both targets"},
            "rules": {"fired": int(len(fired)), "of": int(len(train)),
                      "precision": round(float((fired["label"] == fired["pred"]).mean()), 4) if len(fired) else None},
        },
        "test": {k: metrics(v) for k, v in res.items()},
        "out_of_fold_cascade_all_240": metrics(oof),
        "robustness": {
            "NOT_grouped_repeated_cv_5x5_leaky_for_comparison": cv_scores(df, RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED),
                                                    alpha, thr, use_groups=False),
            "grouped_cv_5fold": cv_scores(
                df, StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED), alpha, thr, use_groups=True),
        },
    }
    report["test"]["cascade"]["confusion_matrix"] = plot_confusion(res["cascade"], RESULTS / "confusion_matrix.png",
                                                                   f"Cascade, held-out test set (n={len(test)})")
    report["test"]["model_only"]["confusion_matrix"] = plot_confusion(res["model_only"], RESULTS / "confusion_matrix_model_only.png",
                                                                      f"Model only, held-out test set (n={len(test)})")
    plot_per_script(report["test"], RESULTS / "per_script.png")
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS / "threshold_grid_train_cv.json").write_text(json.dumps(thr_table, indent=1), encoding="utf-8")
    res["cascade"].to_csv(RESULTS / "test_predictions.csv", index=False, encoding="utf-8")
    write_errors(res["cascade"], oof, RESULTS / "errors.md")

    print(f"alpha={alpha}  thresholds={thr}")
    for name, m in report["test"].items():
        ps = "  ".join(f"{s}:{m['per_script'][s]['macro_f1']:.3f}" for s in SCRIPTS)
        print(f"{name:11s} macroF1={m['macro_f1']:.3f}  FPR={m['fpr_acceptable']:.3f}  "
              f"FPR_auto={m['fpr_acceptable_auto']:.3f}  review={m['review_rate']:.3f}  [{ps}]")
    print(json.dumps(report["robustness"], indent=1))


if __name__ == "__main__":
    main()
