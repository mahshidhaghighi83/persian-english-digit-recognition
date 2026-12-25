"""تبدیل model.joblib به model.js برای صفحه‌ی وب (اجرای مدل داخل مرورگر).

اجرا:
    python export_model.py C:\\heart\\run_ecg\\model.joblib

خروجی: فایل model.js کنار model.joblib. برنامه خودش درستی تبدیل را با مدل اصلی مقایسه می‌کند.
اگر کنار مدل فایل features.csv (ساخته‌شده توسط ecg-train) باشد، همان داده برای مقایسه به کار می‌رود.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np

FEATURES = [
    "n_beats", "hr_bpm", "rr_mean_ms", "sdnn_ms", "rmssd_ms", "pnn50", "pnn20", "rr_cv", "rr_min_ms",
    "rr_max_ms", "rr_max_min_ratio", "rr_mad_ms", "frac_short_rr", "frac_long_rr", "short_long_pairs",
    "sd1_ms", "sd2_ms", "sd1_sd2",
    "beat_corr_mean", "beat_corr_min", "beat_corr_std", "frac_low_corr",
    "r_amp_mean", "r_amp_cv", "r_amp_max_ratio", "qrs_width_mean_ms", "qrs_width_max_ms", "qrs_width_cv",
]


def g(x, digits=None):
    """بدون گرد کردن: برخی آستانه‌های درخت بسیار نزدیک به مقدار ویژگی‌اند و گرد کردن تصمیم را عوض می‌کند."""
    return float(x)


def export_trees(clf, keep):
    trees = []
    for it in clf._predictors:
        nodes = it[0].nodes
        leaf = nodes["is_leaf"].astype(bool)
        trees.append({
            "f": [int(keep[i]) if not leaf[k] else -1 for k, i in enumerate(nodes["feature_idx"])],   # شماره‌ی ویژگی (در ۲۸ ویژگی اصلی)
            "t": [0.0 if leaf[k] else g(v, 12) for k, v in enumerate(nodes["num_threshold"])],
            "l": [-1 if leaf[k] else int(v) for k, v in enumerate(nodes["left"])],
            "r": [-1 if leaf[k] else int(v) for k, v in enumerate(nodes["right"])],
            "m": [int(bool(v)) for v in nodes["missing_go_to_left"]],
            "v": [g(v, 12) for v in nodes["value"]],
        })
    return trees


def predict_from_json(obj, X):
    """همان محاسبه‌ای که مرورگر انجام می‌دهد، با پایتون، برای مقایسه."""
    keep, med = obj["imputer"]["keep"], obj["imputer"]["medians"]
    out = []
    for row in X:
        x = [(med[j] if math.isnan(row[k]) else row[k]) for j, k in enumerate(keep)]
        # ترتیب ستون‌ها در درخت‌ها بر اساس شماره‌ی ویژگی اصلی است
        full = {k: v for k, v in zip(keep, x)}
        raw = obj["gb"]["baseline"]
        for t in obj["gb"]["trees"]:
            n = 0
            while t["l"][n] >= 0:
                v = full[t["f"][n]]
                n = (t["l"][n] if t["m"][n] else t["r"][n]) if math.isnan(v) else (t["l"][n] if v <= t["t"][n] else t["r"][n])
            raw += t["v"][n]
        out.append(1.0 / (1.0 + math.exp(-raw)))
    return np.array(out)


def main(argv):
    if len(argv) < 2:
        raise SystemExit("usage: python export_model.py path\\to\\model.joblib [output_folder]")
    model_path = Path(argv[1])
    out_dir = Path(argv[2]) if len(argv) > 2 else model_path.parent
    b = joblib.load(model_path)
    if b.get("kind") != "ecg":
        raise SystemExit("this model was not trained with ecg-train")
    if list(b["features"]) != FEATURES:
        raise SystemExit("the model uses a different feature list than this exporter")
    if b.get("model_name") != "hist_gb":
        raise SystemExit(f"the web page supports only the hist_gb model, but this file holds {b.get('model_name')!r}. "
                         "Send this message to Claude and ask for the other model type.")
    pipe = b["model"]
    imp, clf = pipe.named_steps["imp"], pipe.named_steps["clf"]
    stats = np.asarray(imp.statistics_, dtype=float)
    keep = [i for i, v in enumerate(stats) if not np.isnan(v)]
    try:
        trees = export_trees(clf, keep)
        baseline = g(np.ravel(clf._baseline_prediction)[0])
    except Exception as exc:                     # نسخه‌ی scikit-learn ساختار داخلی را عوض کرده باشد
        raise SystemExit(f"ERROR: could not read the trees of this model ({type(exc).__name__}: {exc}). "
                         "Send this message and the output of: python -c \"import sklearn; print(sklearn.__version__)\" to Claude.")
    obj = {
        "format": 1, "model_name": b["model_name"], "threshold": g(b["threshold"], 12), "window_sec": float(b["window_sec"]),
        "features": FEATURES,
        "imputer": {"keep": keep, "medians": [g(stats[i], 12) for i in keep]},
        "gb": {"baseline": baseline, "trees": trees},
    }

    # --- مقایسه با مدل اصلی
    feats_csv = model_path.parent / "features.csv"
    if feats_csv.exists():
        import pandas as pd
        X = pd.read_csv(feats_csv)[FEATURES].to_numpy(dtype=float)
        rng = np.random.default_rng(0)
        X = X[rng.choice(len(X), size=min(3000, len(X)), replace=False)]
        src = f"{len(X)} rows of {feats_csv.name}"
    else:
        rng = np.random.default_rng(0)
        med = np.where(np.isnan(stats), 0.0, stats)
        X = med * (1 + 0.5 * rng.standard_normal((2000, len(FEATURES)))) + 0.01 * rng.standard_normal((2000, len(FEATURES)))
        X[rng.random(X.shape) < 0.05] = np.nan
        src = "2000 random rows"
    ref = pipe.predict_proba(X)[:, 1]
    mine = predict_from_json(obj, X)
    diff = float(np.max(np.abs(ref - mine)))
    flips = int(np.sum((ref >= b["threshold"]) != (mine >= obj["threshold"])))
    print(f"trees: {len(obj['gb']['trees'])}, features used: {len(keep)} of {len(FEATURES)}")
    print(f"check on {src}: max difference in probability = {diff:.2e}, decisions that differ = {flips}")
    if diff > 1e-6:
        raise SystemExit("ERROR: the converted model does not match the original. Do not use model.js. Send this output to Claude.")

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "model.js"
    out.write_text("window.HEART_MODEL=" + json.dumps(obj, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"OK. written: {out}  ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main(sys.argv)
