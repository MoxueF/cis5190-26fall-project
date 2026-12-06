"""Image2GPS: DINOv2 + SALAD descriptors with a retrieval-style GPS head.

One fine-tuned SALAD encoder describes each 224x224 photo.  Before encoding,
the photo is bicubically enlarged inside the model (224 -> 448 when time
allows): more, smaller patches gave consistently lower error than 224.
The descriptor is compared with a bank of labelled reference descriptors, and
two estimates from the most similar reference images are averaged:

* cluster vote: the candidates vote for a 40 m region and the estimate is the
  similarity-weighted mean inside the winning region;
* top-5: the similarity-weighted mean of the five best reference images.

The resolution is chosen once, on the first batch, from the number of test
rows reported by preprocess.py and the measured speed, so the 7-minute limit
holds for any test size.

SALAD by Sergio Izquierdo and Javier Civera (GPL-3.0).
https://github.com/serizba/salad/tree/6aede13a3f6c25750bf7fde10209c06cb73060bb
"""

import math
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

_IMPORTED = time.perf_counter()

WIDTH, HEADS = 768, 12
FEATURE_DIM = 8448
# ---- values written by build_submission.py --------------------------------
REFERENCES = 4531          # rows of each reference bank stored in model.pth
RESOLUTIONS = (224, 322, 448)  # encoder input sides with a bank, cheapest first
# ----------------------------------------------------------------------------
# Cost of one image at each side relative to 224 (FP32, measured on 2 vCPUs).
RELATIVE_COST = {224: 1.0, 280: 1.8, 322: 2.8, 392: 4.8, 448: 7.0}
HEAD = "hybrid"            # "hybrid", "cluster" or "top5"
CLUSTER_K, CLUSTER_TAU, RADIUS_M = 20, 0.05, 40.0
TOP_K, TOP_TAU = 5, 0.02
TIME_BUDGET_S = 330.0      # wall-clock target measured from importing this file
UNKNOWN_ROWS = 2000        # assumed test size when preprocess.py did not report one
ROWS_VARIABLE = "IMAGE2GPS_ROWS"


def available_cpus():
    """CPUs this process may really use (affinity and cgroup quota aware)."""
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:
        count = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, count)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        batch, count, _ = x.shape
        qkv = self.qkv(x).reshape(batch, count, 3, HEADS, WIDTH // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        value = F.scaled_dot_product_attention(q, k, v)
        return self.proj(value.transpose(1, 2).reshape(batch, count, WIDTH))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.attn = Attention()
        self.ls1 = nn.ParameterDict({"gamma": nn.Parameter(torch.empty(WIDTH))})
        self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.mlp = nn.ModuleDict(
            {"fc1": nn.Linear(WIDTH, 4 * WIDTH), "fc2": nn.Linear(4 * WIDTH, WIDTH)}
        )
        self.ls2 = nn.ParameterDict({"gamma": nn.Parameter(torch.empty(WIDTH))})

    def forward(self, x):
        x = x + self.attn(self.norm1(x)) * self.ls1["gamma"]
        hidden = self.mlp["fc1"](self.norm2(x))
        return x + self.mlp["fc2"](F.gelu(hidden)) * self.ls2["gamma"]


class DinoBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, WIDTH, 14, 14)})
        self.cls_token = nn.Parameter(torch.empty(1, 1, WIDTH))
        self.mask_token = nn.Parameter(torch.empty(1, WIDTH))
        self.pos_embed = nn.Parameter(torch.empty(1, 1370, WIDTH))
        self.blocks = nn.Sequential(*(Block() for _ in range(12)))
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)

    def forward(self, images):
        patches = self.patch_embed["proj"](images).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.cls_token.expand(len(images), -1, -1), patches], dim=1)
        side = images.shape[-1] // 14
        grid = self.pos_embed[:, 1:].reshape(1, 37, 37, WIDTH).permute(0, 3, 1, 2)
        grid = F.interpolate(
            grid.float(),
            scale_factor=((side + 0.1) / 37, (side + 0.1) / 37),
            mode="bicubic",
            align_corners=False,
        )
        position = torch.cat(
            [self.pos_embed[:, :1], grid.flatten(2).transpose(1, 2)], dim=1
        )
        return self.norm(self.blocks(tokens + position.to(tokens.dtype)))


def matching_weights(scores, dust_bin):
    """Three log-domain Sinkhorn iterations with the extra non-matching cluster."""
    batch, clusters, patches = scores.shape
    scores = torch.cat([scores, dust_bin.expand(batch, 1, patches)], dim=1)
    norm = -math.log(patches + clusters)
    log_a = scores.new_full((clusters + 1,), norm)
    log_a[-1] += math.log(patches - clusters)
    v = scores.new_zeros(batch, patches)
    for _ in range(3):
        u = log_a - torch.logsumexp(scores + v[:, None, :], dim=2)
        v = norm - torch.logsumexp(scores + u[:, :, None], dim=1)
    return (scores[:, :-1] + u[:, :-1, None] + v[:, None, :] - norm).exp()


class SaladPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_features = nn.Sequential(
            nn.Linear(WIDTH, 512), nn.ReLU(), nn.Linear(512, 256)
        )
        self.cluster_features = self.patch_mlp(128)
        self.score = self.patch_mlp(64)
        self.dust_bin = nn.Parameter(torch.empty(()))

    @staticmethod
    def patch_mlp(out_channels):
        return nn.Sequential(
            nn.Conv2d(WIDTH, 512, 1),
            nn.Dropout(0.3),
            nn.ReLU(),
            nn.Conv2d(512, out_channels, 1),
        )

    def forward(self, tokens):
        side = math.isqrt(tokens.shape[1] - 1)
        scene = F.normalize(self.token_features(tokens[:, 0]), dim=1)
        patches = tokens[:, 1:].transpose(1, 2).reshape(-1, WIDTH, side, side)
        features = self.cluster_features(patches).flatten(2)
        weights = matching_weights(self.score(patches).flatten(2), self.dust_bin)
        clusters = torch.bmm(features, weights.transpose(1, 2))
        local = F.normalize(clusters, dim=1).flatten(1)
        return F.normalize(torch.cat([scene, local], dim=1), dim=1)


class SaladEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.ModuleDict({"model": DinoBase()})
        self.aggregator = SaladPool()

    def forward(self, images):
        return self.aggregator(self.backbone["model"](images))


class Model(nn.Module):
    def __init__(self, weights_path=None):
        super().__init__()
        torch.set_num_threads(max(1, min(torch.get_num_threads(), available_cpus(), 8)))
        self.encoder = SaladEncoder().requires_grad_(False)
        n = REFERENCES
        for side in RESOLUTIONS:  # float16 halves the checkpoint; cast once at first use
            self.register_buffer(
                f"reference_features_{side}", torch.empty(n, FEATURE_DIM, dtype=torch.float16)
            )
        self.register_buffer("reference_xy", torch.empty(n, 2, dtype=torch.float64))
        self.register_buffer("reference_source", torch.empty(n, dtype=torch.long))
        self.register_buffer("origin_degrees", torch.empty(2, dtype=torch.float64))
        self.register_buffer("meters_per_degree", torch.empty(2, dtype=torch.float64))
        self.register_buffer(
            "_rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "_rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )
        self._side = None       # chosen on the first batch, then fixed
        self._bank = {}
        self._source_xy = None
        self.eval()

    # ---- encoder ---------------------------------------------------------
    @torch.inference_mode()
    def describe(self, pixels, side=224):
        """uint8 RGB [N, 3, 224, 224] -> unit descriptors, encoded at ``side`` pixels."""
        if pixels.dtype != torch.uint8 or pixels.shape[1:] != (3, 224, 224):
            raise ValueError("Expected uint8 RGB [N, 3, 224, 224]")
        image = pixels.to(torch.float32)
        if side != 224:
            image = F.interpolate(
                image, size=(side, side), mode="bicubic", align_corners=False
            ).clamp(0, 255)
        image = ((image / 255 - self._rgb_mean) / self._rgb_std).contiguous()
        return self.encoder(image)

    # ---- head ------------------------------------------------------------
    def _candidates(self, similarity):
        """Best similarity per reference image (a panorama's 48 views vote once)."""
        if self._source_xy is None:
            sources = int(self.reference_source.max()) + 1
            order = torch.arange(len(self.reference_source))
            first = torch.full((sources,), len(order), dtype=torch.long)
            first = first.scatter_reduce(0, self.reference_source, order, "amin")
            self._source_xy, self._sources = self.reference_xy[first], sources
        batch = len(similarity)
        scores = similarity.new_full((batch, self._sources), -torch.inf).scatter_reduce(
            1, self.reference_source.expand(batch, -1), similarity, "amax"
        )
        top, index = scores.topk(min(max(CLUSTER_K, TOP_K), self._sources), dim=1)
        return top, self._source_xy[index]

    @staticmethod
    def _weighted_mean(weight, xy):
        return (weight[:, :, None] * xy).sum(1) / weight.sum(1, keepdim=True)

    def _cluster_vote(self, top, xy):
        top, xy = top[:, :CLUSTER_K], xy[:, :CLUSTER_K]
        weight = ((top - top[:, :1]) / CLUSTER_TAU).exp()
        near = torch.cdist(xy, xy) <= RADIUS_M
        best = (near * weight[:, None, :]).sum(2).argmax(1)
        return self._weighted_mean(weight * near[torch.arange(len(top)), best], xy)

    def _top_k(self, top, xy):
        top, xy = top[:, :TOP_K], xy[:, :TOP_K]
        return self._weighted_mean(((top - top[:, :1]) / TOP_TAU).exp(), xy)

    def locate(self, descriptors, side=224):
        if side not in self._bank:
            self._bank[side] = getattr(self, f"reference_features_{side}").float()
        similarity = (descriptors @ self._bank[side].T).double()
        top, xy = self._candidates(similarity)
        if HEAD == "cluster":
            offsets = self._cluster_vote(top, xy)
        elif HEAD == "top5":
            offsets = self._top_k(top, xy)
        else:
            offsets = (self._cluster_vote(top, xy) + self._top_k(top, xy)) / 2
        return offsets / self.meters_per_degree + self.origin_degrees

    # ---- budget ----------------------------------------------------------
    def _choose_side(self, first_batch):
        """Largest encoder input whose projected run time fits the budget."""
        try:
            rows = int(os.environ[ROWS_VARIABLE])
        except (KeyError, ValueError):
            rows = UNKNOWN_ROWS
        base = RESOLUTIONS[0]
        self.describe(first_batch[:2], base)  # warm-up
        tick = time.perf_counter()
        self.describe(first_batch, base)
        per_image = (time.perf_counter() - tick) / len(first_batch) / RELATIVE_COST[base]
        left = TIME_BUDGET_S - (time.perf_counter() - _IMPORTED)
        chosen = base
        for side in RESOLUTIONS:
            if max(rows, len(first_batch)) * per_image * RELATIVE_COST[side] * 1.25 <= left:
                chosen = side
        return chosen

    @torch.inference_mode()
    def forward(self, batch):
        if isinstance(batch, (tuple, list)):
            if not batch:
                return self.origin_degrees.new_empty((0, 2))
            batch = torch.stack([torch.as_tensor(image) for image in batch])
        else:
            batch = torch.as_tensor(batch)
        if len(batch) == 0:
            return self.origin_degrees.new_empty((0, 2))
        out = []
        for pixels in batch.split(16):
            if self._side is None:
                self._side = self._choose_side(pixels)
            side = self._side
            # safety valve: past the budget, finish at the cheapest resolution
            if time.perf_counter() - _IMPORTED > TIME_BUDGET_S:
                side = RESOLUTIONS[0]
            out.append(self.locate(self.describe(pixels, side), side))
        return torch.cat(out)

    def predict(self, batch):
        return self(batch)


def get_model():
    return Model()
