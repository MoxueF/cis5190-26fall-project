"""Does adding the course starter photos to the reference bank help?

Three protocols on the 399 starter photos: (a) bank without them (current
submission), (b) leave-one-GPS-point-out, (c) leave-one-image-out.  (c) mimics
a test set drawn from the same shooting session as the starter photos.
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import its_head as H
from its_lib import MODELS, Pack, haversine_m, metrics
from its_lib import CACHE, PACK, RESULTS  # noqa: E402,F401

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--cache", type=Path, default=CACHE); ap.add_argument("--out", type=Path, default=RESULTS / "starter_bank")
    a = ap.parse_args(); pack = Pack(a.pack); table = pack.train_table()
    gps_s = pack.test_gps("starter"); names = pack.test_paths("starter")
    numbers = np.array([int(re.search(r"(\d+)", n).group(1)) for n in names])
    point = np.unique(np.round(gps_s, 7), axis=0, return_inverse=True)[1].ravel()
    span = np.arange(numbers.min(), numbers.max() + 1); missing = np.setdiff1d(span, numbers)
    report = {"starter_images": len(names), "gps_points": int(point.max() + 1),
              "images_per_point_median": float(np.median(np.bincount(point))),
              "file_number_range": [int(numbers.min()), int(numbers.max())],
              "numbers_missing_in_range": int(len(missing)),
              "missing_by_fifths_of_range": np.histogram(missing, bins=5, range=(span[0], span[-1] + 1))[0].tolist()}
    for model in MODELS:
        head = pack.weights(model)["head"]
        R = head["reference_features"].numpy(); D = np.load(a.cache / "desc" / f"starter__orig__{model}.npy")
        base = H.Bank(R, table["gps"], table["source"])
        geo = base.geo
        def run(test_idx, keep_idx):
            feats = np.concatenate([R, D[keep_idx]]); gps = np.concatenate([table["gps"], gps_s[keep_idx]])
            source = np.concatenate([table["source"], 10_000 + keep_idx])
            bank = H.Bank(feats, gps, source, geo)
            return geo.to_gps(H.krr(bank.similarity(D[test_idx]), bank))
        res = {"bank_without_starter": metrics(haversine_m(geo.to_gps(H.krr(base.similarity(D), base)), gps_s))}
        # (b) leave-one-point-out in 8 folds of points
        pred = np.zeros_like(gps_s); folds = np.arange(point.max() + 1) % 8
        for f in range(8):
            test = np.flatnonzero(folds[point] == f); keep = np.flatnonzero(folds[point] != f)
            pred[test] = run(test, keep)
        res["leave_point_out"] = metrics(haversine_m(pred, gps_s))
        # (c) leave-one-image-out, approximated by 8 random folds of images (87.5% of siblings stay)
        rng = np.random.default_rng(0); folds_i = rng.permutation(len(D)) % 8
        for f in range(8):
            test = np.flatnonzero(folds_i == f); keep = np.flatnonzero(folds_i != f)
            pred[test] = run(test, keep)
        res["random_image_holdout_12.5pct"] = metrics(haversine_m(pred, gps_s))
        # 23% holdout like 120 of 520
        folds_i = rng.permutation(len(D)) % 13
        test = np.flatnonzero(folds_i < 3); keep = np.flatnonzero(folds_i >= 3)
        res["random_image_holdout_23pct"] = metrics(haversine_m(run(test, keep), gps_s[test]))
        # effect on the other external sets of adding all starter photos
        for name in ("2026", "2025"):
            Q = np.load(a.cache / "desc" / f"{name}__orig__{model}.npy"); g = pack.test_gps(name)
            feats = np.concatenate([R, D]); bank = H.Bank(feats, np.concatenate([table["gps"], gps_s]),
                np.concatenate([table["source"], 10_000 + np.arange(len(D))]), geo)
            res[f"{name}_with_starter_in_bank"] = metrics(haversine_m(geo.to_gps(H.krr(bank.similarity(Q), bank)), g))
            res[f"{name}_baseline"] = metrics(haversine_m(geo.to_gps(H.krr(base.similarity(Q), base)), g))
        report[model] = res
        print(model, {k: (round(v["mean"], 2), round(v["median"], 2), v["over100"]) for k, v in res.items()}, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "starter_bank.json").write_text(json.dumps(report, indent=1))
    print({k: v for k, v in report.items() if k not in MODELS})
if __name__ == "__main__":
    main()
