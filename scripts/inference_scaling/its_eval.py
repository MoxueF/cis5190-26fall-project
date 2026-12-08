"""One harness for every inference configuration of the study.

A pipeline is described by a small dict:

    {"models": ["contrastive"], "views": ["orig"], "tag": "", "view_fusion": "desc-mean",
     "model_fusion": "pred-mean", "head": ("krr", {"width": 0.02, "ridge": 1.0})}

and is scored under four protocols:

* ``2026`` / ``2025`` / ``starter``: external sets against the training bank;
* ``starter_cv``: the starter photos again, but with the other starter photos
  added to the bank (two repeats of 4-fold over images).  The 120 leaderboard
  images appear to be the held-out quarter of that same photo sequence, so this
  is the closest available proxy for the leaderboard.
"""

from pathlib import Path

import numpy as np

import its_head as H
from its_lib import Geo, Pack, cosine, fit_krr, haversine_m, metrics, predict_krr, source_weights


def hybrid_vote(similarity, bank):
    cluster = H.cluster_vote(similarity, bank, k=20, tau=0.05, radius=40.0)
    visual = H.topk_softmax(similarity, bank, k=5, tau=0.02)
    return (cluster + visual) / 2


HEADS = {
    "hybrid": hybrid_vote,
    "krr": None,  # handled separately (needs fitted coefficients)
    "topk": H.topk_softmax,
    "cluster": H.cluster_vote,
    "geomedian": H.geometric_median,
    "nw": H.nadaraya_watson,
}


class _View:
    """Minimal Bank stand-in exposing what the retrieval heads need."""

    def __init__(self, xy, source):
        self.xy, self.source = xy, source
        self.weights = source_weights(source)
        self.source_ids, self.source_index = np.unique(source, return_inverse=True)
        self.source_xy = xy[np.unique(self.source_index, return_index=True)[1]]


class Study:
    def __init__(self, pack, cache, repeats=2, folds=4, seed=0):
        self.pack = pack if isinstance(pack, Pack) else Pack(pack)
        self.desc_dir = Path(cache) / "desc"
        self.table = self.pack.train_table()
        self.gps = {n: self.pack.test_gps(n) for n in ("2026", "2025", "starter")}
        self.geo = Geo(self.table["gps"])
        self.train_xy = self.geo.to_xy(self.table["gps"])
        self.starter_xy = self.geo.to_xy(self.gps["starter"])
        count = len(self.gps["starter"])
        rng = np.random.default_rng(seed)
        self.splits = []
        for _ in range(repeats):
            order = rng.permutation(count) % folds
            self.splits += [np.flatnonzero(order == f) for f in range(folds)]
        self._desc, self._gram, self._coef, self._sim = {}, {}, {}, {}

    # -- cached arrays ------------------------------------------------------
    def desc(self, name, view, model, tag=""):
        key = (name, view, model, tag)
        if key not in self._desc:
            self._desc[key] = np.load(self.desc_dir / f"{name}__{view}{tag}__{model}.npy")
        return self._desc[key]

    def reference(self, model, tag=""):
        """Training references; the packed (GPU) features for plain fp32."""
        if tag == "":
            key = ("ref", model)
            if key not in self._desc:
                self._desc[key] = self.pack.weights(model)["head"]["reference_features"].numpy()
            return self._desc[key]
        return self.desc("train", "orig", model, tag)

    def gram(self, model, tag):
        """Cosines among [training references ; starter photos]."""
        key = (model, tag)
        if key not in self._gram:
            both = np.concatenate([self.reference(model, tag), self.desc("starter", "orig", model, tag)])
            self._gram[key] = cosine(both, both)
        return self._gram[key]

    def bank_rows(self, split):
        """Row indices into [train ; starter] for a protocol (None = train only)."""
        n = len(self.train_xy)
        if split is None:
            return np.arange(n)
        keep = np.setdiff1d(np.arange(len(self.starter_xy)), self.splits[split])
        return np.concatenate([np.arange(n), n + keep])

    def bank_view(self, split):
        rows = self.bank_rows(split)
        xy = np.concatenate([self.train_xy, self.starter_xy])[rows]
        source = np.concatenate([self.table["source"], 100_000 + np.arange(len(self.starter_xy))])[rows]
        return _View(xy, source)

    def coef(self, models, tag, split, width, ridge):
        key = (tuple(models), tag, split, width, ridge)
        if key not in self._coef:
            rows = self.bank_rows(split)
            gram = np.mean([self.gram(m, tag)[np.ix_(rows, rows)] for m in models], axis=0)
            view = self.bank_view(split)
            self._coef[key] = fit_krr(gram, view.xy, view.weights, width, ridge)
        return self._coef[key]

    def similarity(self, queries, model, tag, split):
        both = np.concatenate([self.reference(model, tag), self.desc("starter", "orig", model, tag)])
        return cosine(queries, both[self.bank_rows(split)])

    # -- prediction -----------------------------------------------------------
    def _head(self, S, models, tag, split, head):
        kind, params = head
        if kind == "krr":
            coef = self.coef(models, tag, split, params.get("width", 0.02), params.get("ridge", 1.0))
            return predict_krr(S, coef, self.bank_view(split).xy, params.get("width", 0.02))
        return HEADS[kind](S, self.bank_view(split), **params)

    def predict(self, pipe, name, split=None, rows=None):
        """Metric offsets for set ``name`` (rows = subset of query indices)."""
        tag, views, models = pipe.get("tag", ""), pipe["views"], pipe["models"]
        head = pipe.get("head", ("krr", {}))
        per_model = []
        for model in models:
            D = [self.desc(name, v, model, tag) for v in views]
            if rows is not None:
                D = [d[rows] for d in D]
            fusion = pipe.get("view_fusion", "desc-mean")
            if fusion == "desc-mean" or len(D) == 1:
                mean = np.mean(D, axis=0)
                mean /= np.linalg.norm(mean, axis=1, keepdims=True)
                per_model.append(("S", self.similarity(mean, model, tag, split)))
            elif fusion == "sim-mean":
                per_model.append(("S", np.mean([self.similarity(d, model, tag, split) for d in D], axis=0)))
            elif fusion in ("pred-mean", "pred-median"):
                preds = [self._head(self.similarity(d, model, tag, split), [model], tag, split, head) for d in D]
                reduce = np.mean if fusion == "pred-mean" else np.median
                per_model.append(("xy", reduce(preds, axis=0)))
            else:
                raise ValueError(fusion)
        fusion = pipe.get("model_fusion", "pred-mean")
        if fusion == "sim-mean" and all(kind == "S" for kind, _ in per_model):
            return self._head(np.mean([v for _, v in per_model], axis=0), models, tag, split, head)
        preds = [v if kind == "xy" else self._head(v, [m], tag, split, head)
                 for (kind, v), m in zip(per_model, models)]
        weights = pipe.get("model_weights")
        if fusion == "pred-median":
            return np.median(preds, axis=0)
        return np.average(preds, axis=0, weights=weights)

    def errors(self, pipe, protocols=("2026", "2025", "starter", "starter_cv")):
        out = {}
        for name in protocols:
            if name == "starter_cv":
                total = np.zeros(len(self.starter_xy))
                for split, rows in enumerate(self.splits):
                    xy = self.predict(pipe, "starter", split, rows)
                    total[rows] += haversine_m(self.geo.to_gps(xy), self.gps["starter"][rows])
                out[name] = total / (len(self.splits) // 4)  # mean over repeats, per image
            else:
                xy = self.predict(pipe, name)
                out[name] = haversine_m(self.geo.to_gps(xy), self.gps[name])
        return out


def summarize(errors):
    row = {}
    for name, err in errors.items():
        m = metrics(err)
        row.update({f"{name}_{k}": v for k, v in m.items() if k in ("mean", "median", "p90", "p95", "acc10", "acc20", "over100")})
    if "2026" in errors and "2025" in errors:
        both = metrics(np.concatenate([errors["2026"], errors["2025"]]))
        row.update({f"combined_{k}": v for k, v in both.items() if k in ("mean", "median", "p90", "p95", "over100")})
    return row
