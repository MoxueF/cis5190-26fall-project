"""Localisation heads that reuse one query-to-reference similarity matrix.

Every method maps cosine similarities S [Q, N] (float64 numpy) and a reference
Bank to metric offsets [Q, 2].  None of them touches the vision encoder, so
they cost well under a millisecond per image at inference time.
"""

import numpy as np
import torch

from its_lib import Geo, cosine, fit_krr, predict_krr, source_weights


class Bank:
    """Reference descriptors with labels, source ids and cached KRR fits."""

    def __init__(self, feats, gps, source, geo=None, gram=None):
        self.feats = torch.as_tensor(np.asarray(feats))
        self.gps = np.asarray(gps, dtype=np.float64)
        self.geo = geo or Geo(self.gps)
        self.xy = self.geo.to_xy(self.gps)
        self.source = np.asarray(source)
        self.weights = source_weights(self.source)
        self._gram = gram
        self._coef = {}
        # one row per source for source-level voting
        self.source_ids, self.source_index = np.unique(self.source, return_inverse=True)
        first = np.unique(self.source_index, return_index=True)[1]
        self.source_xy = self.xy[first]

    def gram(self):
        if self._gram is None:
            self._gram = cosine(self.feats, self.feats)
        return self._gram

    def coef(self, width=0.02, ridge=1.0, weighting="source"):
        key = (width, ridge, weighting)
        if key not in self._coef:
            weights = self.weights if weighting == "source" else np.ones(len(self.xy))
            self._coef[key] = fit_krr(self.gram(), self.xy, weights, width, ridge)
        return self._coef[key]

    def subset(self, keep):
        keep = np.asarray(keep)
        gram = self.gram()[np.ix_(keep, keep)] if self._gram is not None else None
        return Bank(self.feats[keep], self.gps[keep], self.source[keep], self.geo, gram)

    def similarity(self, queries):
        return cosine(queries, self.feats)


# ----------------------------------------------------------------------------
# Kernel regression family
# ----------------------------------------------------------------------------
def krr(S, bank, width=0.02, ridge=1.0, weighting="source"):
    return predict_krr(S, bank.coef(width, ridge, weighting), bank.xy, width)


def nadaraya_watson(S, bank, width=0.02, weighting="source"):
    kernel = np.exp((S - S.max(1, keepdims=True)) / width)
    if weighting == "source":
        kernel = kernel * bank.weights
    return (kernel @ bank.xy) / kernel.sum(1, keepdims=True)


def local_krr(S, bank, k=100, width=0.02, ridge=1.0, chunk=256):
    """Fit a fresh KRR on each query's k most similar references."""
    gram = torch.from_numpy(bank.gram())
    sims = torch.from_numpy(S)
    xy = torch.from_numpy(bank.xy)
    weights = torch.from_numpy(bank.weights)
    out = []
    for part in sims.split(chunk):
        top, index = part.topk(k, dim=1)
        local = gram[index[:, :, None], index[:, None, :]]
        kernel = ((local - 1.0) / width).exp()
        eye = torch.eye(k, dtype=torch.bool)
        kernel[:, eye] = 1.0 + ridge / weights[index]
        targets = torch.cat([xy[index], torch.ones(len(part), k, 1, dtype=xy.dtype)], dim=2)
        coefficients = torch.cholesky_solve(targets, torch.linalg.cholesky(kernel))
        query = ((top - top[:, :1]) / width).exp()
        fitted = torch.einsum("qk,qkc->qc", query, coefficients)
        mass = fitted[:, 2:3]
        fallback = torch.einsum("qk,qkc->qc", query, xy[index]) / query.sum(1, keepdim=True)
        out.append(torch.where(mass > 1e-7, fitted[:, :2] / mass.clamp_min(1e-7), fallback))
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------
# Retrieval family
# ----------------------------------------------------------------------------
def source_scores(S, bank, reduce="max"):
    """Collapse view-level similarities to one score per original image."""
    sims = torch.from_numpy(S)
    index = torch.from_numpy(bank.source_index)
    count = len(bank.source_ids)
    if reduce == "max":
        out = torch.full((len(S), count), -np.inf, dtype=sims.dtype)
        return out.scatter_reduce(1, index.expand(len(S), -1), sims, "amax").numpy()
    raise ValueError(reduce)


def candidates(S, bank, k, dedupe):
    """Top-k (similarity, xy) candidates, optionally one per source image."""
    if dedupe:
        scores, xy = torch.from_numpy(source_scores(S, bank)), bank.source_xy
    else:
        scores, xy = torch.from_numpy(S), bank.xy
    top, index = scores.topk(min(k, scores.shape[1]), dim=1)
    return top.numpy(), xy[index.numpy()]


def top1(S, bank):
    return bank.xy[S.argmax(1)]


def topk_softmax(S, bank, k=5, tau=0.02, dedupe=True):
    top, xy = candidates(S, bank, k, dedupe)
    weight = np.exp((top - top[:, :1]) / tau)
    return (weight[:, :, None] * xy).sum(1) / weight.sum(1, keepdims=True)


def geometric_median(S, bank, k=10, tau=0.02, dedupe=True, iterations=40):
    top, xy = candidates(S, bank, k, dedupe)
    weight = np.exp((top - top[:, :1]) / tau)
    guess = (weight[:, :, None] * xy).sum(1) / weight.sum(1, keepdims=True)
    for _ in range(iterations):
        distance = np.linalg.norm(xy - guess[:, None, :], axis=2).clip(1e-3)
        scaled = weight / distance
        guess = (scaled[:, :, None] * xy).sum(1) / scaled.sum(1, keepdims=True)
    return guess


def cluster_vote(S, bank, k=20, tau=0.02, radius=25.0, dedupe=True, inner="mean", width=0.02):
    """Pick the heaviest geographic cluster among the candidates, then regress inside it.

    Each candidate is scored by the kernel mass of all candidates within
    ``radius`` metres of it; the best-scoring candidate defines the region.
    This avoids averaging two far-apart look-alike places.
    """
    top, xy = candidates(S, bank, k, dedupe)
    weight = np.exp((top - top[:, :1]) / tau)
    distance = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=3)
    near = distance <= radius
    score = (near * weight[:, None, :]).sum(2)
    best = score.argmax(1)
    rows = np.arange(len(S))
    member = near[rows, best]
    if inner == "mean":
        w = weight * member
        return (w[:, :, None] * xy).sum(1) / w.sum(1, keepdims=True)
    if inner == "krr":  # global KRR restricted to references inside the chosen region
        centre = xy[rows, best]
        mask = np.linalg.norm(bank.xy[None, :, :] - centre[:, None, :], axis=2) <= radius
        masked = np.where(mask, S, -np.inf)
        kernel = np.exp((masked - masked.max(1, keepdims=True)) / width)
        if True:
            kernel = kernel * bank.weights
        return (kernel @ bank.xy) / kernel.sum(1, keepdims=True)
    raise ValueError(inner)


def cluster_gate(S, bank, base_xy, k=20, tau=0.02, radius=25.0, dedupe=True, limit=None):
    """Keep ``base_xy`` unless it falls outside the winning cluster.

    If the base prediction (e.g. KRR) is farther than ``limit`` (default: radius)
    from the heaviest cluster, replace it with that cluster's weighted mean.
    """
    voted = cluster_vote(S, bank, k, tau, radius, dedupe)
    limit = radius if limit is None else limit
    far = np.linalg.norm(base_xy - voted, axis=1) > limit
    return np.where(far[:, None], voted, base_xy), far


# ----------------------------------------------------------------------------
# Confidence signals (all from the same similarity matrix)
# ----------------------------------------------------------------------------
def confidence_signals(S, bank, k=20, tau=0.02):
    top, xy = candidates(S, bank, k, dedupe=True)
    weight = np.exp((top - top[:, :1]) / tau)
    prob = weight / weight.sum(1, keepdims=True)
    centre = (prob[:, :, None] * xy).sum(1)
    spread = np.sqrt((prob * ((xy - centre[:, None, :]) ** 2).sum(2)).sum(1))
    # effective number of distinct 25 m regions among candidates
    distance = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=3)
    region_mass = ((distance <= 25.0) * prob[:, None, :]).sum(2).max(1)
    return {
        "top1": top[:, 0],
        "margin": top[:, 0] - top[:, 1],
        "margin5": top[:, 0] - top[:, 4],
        "entropy": -(prob * np.log(prob.clip(1e-12))).sum(1),
        "spread_m": spread,
        "best_region_mass": region_mass,
        "top1_top2_distance_m": np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1),
    }
