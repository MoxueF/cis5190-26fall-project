"""Shared pieces of the inference-time scaling study.

Everything here works on the packed inputs written by pack_for_cloud.py and on
cached descriptors, so that analyses never have to re-run the vision encoder.
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from model import WIDTH, Block, SaladEncoder, SaladPool, matching_weights  # noqa: E402

HOME = ROOT / "outputs/inference_scaling"
PACK, CACHE, RESULTS = HOME / "pack", HOME / "cache", HOME / "results"
PRETRAINED = ROOT / "checkpoints/dino_salad.ckpt"

EARTH_RADIUS_M = 6_371_000
MODELS = ("frozen", "triplet", "contrastive")
TEST_SETS = {
    "2026": "test_2026-12_asasun287",
    "2025": "test_2025-12_tianyi",
    "starter": "test_starter",
}
RGB_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
RGB_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def haversine_m(pred, gps):
    pred, gps = np.asarray(pred, dtype=np.float64), np.asarray(gps, dtype=np.float64)
    dlat, dlon = np.radians(gps - pred).T
    cosines = np.cos(np.radians(gps[:, 0])) * np.cos(np.radians(pred[:, 0]))
    h = np.sin(dlat / 2) ** 2 + cosines * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(h.clip(0, 1)))


def metrics(errors):
    d = np.asarray(errors, dtype=np.float64)
    return {
        "n": int(len(d)),
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "p90": float(np.percentile(d, 90)),
        "p95": float(np.percentile(d, 95)),
        **{f"acc{t}": float((d <= t).mean()) for t in (5, 10, 20, 50)},
        "over100": int((d > 100).sum()),
    }


def paired(new, old):
    """Paired comparison of two per-image error vectors (new - old)."""
    delta = np.asarray(new) - np.asarray(old)
    rng = np.random.default_rng(0)
    boots = delta[rng.integers(0, len(delta), (2000, len(delta)))].mean(1)
    return {
        "mean_delta": float(delta.mean()),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "improved": int((delta < -1e-9).sum()),
        "worsened": int((delta > 1e-9).sum()),
    }


# --------------------------------------------------------------------------
# Packed inputs
# --------------------------------------------------------------------------
class Pack:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.info = json.loads((self.folder / "PACK_DONE.json").read_text("utf-8"))

    def weights(self, name):
        return torch.load(
            self.folder / f"weights_{name}.pt", map_location="cpu", weights_only=True
        )

    def _stack(self, names):
        return np.concatenate([np.load(self.folder / n, mmap_mode="r") for n in names])

    def train_pixels(self):
        return self._stack(self.info["training"]["files"])

    def train_table(self):
        with (self.folder / "train_views.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        return {
            "source": np.array([int(r["source"]) for r in rows]),
            "is_photo": np.array([r["image_type"] == "photo" for r in rows]),
            "contributor": np.array([r["contributor"] for r in rows]),
            "path": np.array([r["image_path"] for r in rows]),
            "gps": np.array([[float(r["latitude"]), float(r["longitude"])] for r in rows]),
            "yaw": np.array([float(r["yaw_deg"] or "nan") for r in rows]),
            "pitch": np.array([float(r["pitch_deg"] or "nan") for r in rows]),
        }

    def test_pixels(self, name, draft=False):
        if name == "starter":
            key = "files_224draft" if draft else "files_224"
            return self._stack(self.info["tests"]["starter"][key])
        full = TEST_SETS[name].removeprefix("test_")
        return self._stack(self.info["tests"][full]["files"])

    def test_gps(self, name):
        with (self.folder / f"{TEST_SETS[name]}_metadata.csv").open(
            encoding="utf-8-sig"
        ) as stream:
            rows = list(csv.DictReader(stream))
        return np.array([[float(r["latitude"]), float(r["longitude"])] for r in rows])

    def test_paths(self, name):
        with (self.folder / f"{TEST_SETS[name]}_metadata.csv").open(
            encoding="utf-8-sig"
        ) as stream:
            return [r["image_path"] for r in csv.DictReader(stream)]


# --------------------------------------------------------------------------
# Shared-trunk encoder: blocks 0-10 run once, each model adds its own tail
# --------------------------------------------------------------------------
class Tail(nn.Module):
    """Last DINOv2 block, final LayerNorm and SALAD pooling of one model."""

    def __init__(self):
        super().__init__()
        self.block = Block()
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)
        self.aggregator = SaladPool()

    def forward(self, tokens):
        return self.pool(self.norm(self.block(tokens)))

    def pool(self, tokens):
        """SaladPool.forward for any square token grid (16x16 at 224, 23x23 at 322)."""
        agg = self.aggregator
        side = math.isqrt(tokens.shape[1] - 1)
        scene = F.normalize(agg.token_features(tokens[:, 0]), dim=1)
        patches = tokens[:, 1:].transpose(1, 2).reshape(-1, WIDTH, side, side)
        features = agg.cluster_features(patches).flatten(2)
        weights = matching_weights(agg.score(patches).flatten(2), agg.dust_bin)
        clusters = torch.bmm(features, weights.transpose(1, 2))
        local = F.normalize(clusters, dim=1).flatten(1)
        return F.normalize(torch.cat([scene, local], dim=1), dim=1)

    @staticmethod
    def convert(state):
        """Map model.py checkpoint keys (encoder.*) onto this module."""
        mapped = {}
        for key, value in state.items():
            key = key.removeprefix("encoder.")
            if key.startswith("backbone.model.blocks.11."):
                mapped["block." + key.removeprefix("backbone.model.blocks.11.")] = value
            elif key.startswith("backbone.model.norm."):
                mapped["norm." + key.removeprefix("backbone.model.norm.")] = value
            elif key.startswith("aggregator."):
                mapped[key] = value
        return mapped


class SharedSalad(nn.Module):
    def __init__(self, pretrained, tails):
        """pretrained: path of dino_salad.ckpt; tails: {name: checkpoint-style dict}."""
        super().__init__()
        base = torch.load(pretrained, map_location="cpu", weights_only=True)
        encoder = SaladEncoder()
        encoder.load_state_dict(base, strict=True)
        self.dino = encoder.backbone["model"]
        self.tails = nn.ModuleDict()
        for name, state in tails.items():
            tail = Tail()
            source = Tail.convert(state if state is not None else base)
            tail.load_state_dict(source, strict=True)
            self.tails[name] = tail
        self.dino.blocks = self.dino.blocks[:-1]  # the last block lives in the tails
        del self.dino.norm
        self.requires_grad_(False).eval()

    def trunk(self, images):
        dino = self.dino
        patches = dino.patch_embed["proj"](images).flatten(2).transpose(1, 2)
        tokens = torch.cat([dino.cls_token.expand(len(images), -1, -1), patches], dim=1)
        if tokens.shape[1] == dino.pos_embed.shape[1]:
            # The final 518 px encoder uses the native 37 x 37 positions.
            return dino.blocks(tokens + dino.pos_embed.to(tokens.dtype))
        grid = dino.pos_embed[:, 1:].reshape(1, 37, 37, WIDTH).permute(0, 3, 1, 2)
        side = images.shape[-1] // 14
        grid = F.interpolate(
            grid.float(),
            scale_factor=((side + 0.1) / 37, (side + 0.1) / 37),
            mode="bicubic",
            align_corners=False,
        )
        position = torch.cat(
            [dino.pos_embed[:, :1], grid.flatten(2).transpose(1, 2)], dim=1
        )
        return dino.blocks(tokens + position.to(tokens.dtype))

    def forward(self, images, names=None):
        tokens = self.trunk(images)
        return {n: self.tails[n](tokens) for n in (names or self.tails.keys())}


def normalize_pixels(pixels, resolution=224):
    """uint8 or float [0, 255] RGB -> ImageNet-normalised float32.

    ``resolution`` > 224 bicubically enlarges the 224x224 input inside the model
    (more, smaller patches per image; no new information is added).
    """
    pixels = pixels.to(torch.float32)
    if resolution != pixels.shape[-1]:
        pixels = F.interpolate(
            pixels, size=(resolution, resolution), mode="bicubic", align_corners=False
        ).clamp(0, 255)
    return ((pixels / 255 - RGB_MEAN) / RGB_STD).contiguous()


def build_shared(pack, pretrained, names=MODELS):
    tails = {n: pack.weights(n)["tail"] for n in names}
    return SharedSalad(pretrained, tails)


# --------------------------------------------------------------------------
# Test-time augmentation views.  Input and output: float32 [N, 3, 224, 224]
# in the 0-255 range, i.e. everything is derived from the 224x224 input the
# course contract hands to model.predict.
# --------------------------------------------------------------------------
def _crop(x, left, top, width, height):
    """Crop a box given in fractions of the image and resize back to 224."""
    size = x.shape[-1]
    l, t = round(left * size), round(top * size)
    w, h = round(width * size), round(height * size)
    out = F.interpolate(
        x[..., t : t + h, l : l + w], size=(size, size), mode="bicubic", align_corners=False
    )
    return out.clamp(0, 255)


def _perspective(x, yaw_deg, fov_deg=53.0):
    """Re-render as if the camera had turned by yaw_deg (pure rotation homography)."""
    n, _, h, w = x.shape
    f = 1.0 / math.tan(math.radians(fov_deg) / 2)  # focal length in half-widths
    yaw = math.radians(yaw_deg)
    ys, xs = torch.meshgrid(
        torch.linspace(-1 + 1 / h, 1 - 1 / h, h), torch.linspace(-1 + 1 / w, 1 - 1 / w, w), indexing="ij"
    )
    rays = torch.stack([xs, ys, torch.full_like(xs, f)], dim=-1)
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    turned = rays @ rotation.T
    grid = torch.stack([turned[..., 0] / turned[..., 2] * f, turned[..., 1] / turned[..., 2] * f], dim=-1)
    out = F.grid_sample(
        x, grid.expand(n, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=False
    )
    return out.clamp(0, 255)


def _gamma(x, gamma):
    return 255 * (x / 255).clamp(0, 1) ** gamma


def _contrast(x, factor):
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * factor + mean).clamp(0, 255)


VIEWS = {
    "orig": lambda x: x,
    "hflip": lambda x: x.flip(-1),
    "center90": lambda x: _crop(x, 0.05, 0.05, 0.90, 0.90),
    "center80": lambda x: _crop(x, 0.10, 0.10, 0.80, 0.80),
    "center70": lambda x: _crop(x, 0.15, 0.15, 0.70, 0.70),
    "left80": lambda x: _crop(x, 0.00, 0.10, 0.80, 0.80),
    "right80": lambda x: _crop(x, 0.20, 0.10, 0.80, 0.80),
    "tl80": lambda x: _crop(x, 0.00, 0.00, 0.80, 0.80),
    "tr80": lambda x: _crop(x, 0.20, 0.00, 0.80, 0.80),
    "bl80": lambda x: _crop(x, 0.00, 0.20, 0.80, 0.80),
    "br80": lambda x: _crop(x, 0.20, 0.20, 0.80, 0.80),
    "top80": lambda x: _crop(x, 0.10, 0.00, 0.80, 0.80),
    "bottom80": lambda x: _crop(x, 0.10, 0.20, 0.80, 0.80),
    "gamma080": lambda x: _gamma(x, 0.80),
    "gamma125": lambda x: _gamma(x, 1.25),
    "contrast120": lambda x: _contrast(x, 1.20),
    "bright110": lambda x: (x * 1.10).clamp(0, 255),
    "yaw-8": lambda x: _perspective(x, -8.0),
    "yaw+8": lambda x: _perspective(x, 8.0),
}


# --------------------------------------------------------------------------
# Kernel ridge regression head (same maths as scripts/train.py::fit_head and
# Model.predict_descriptors), written so that variants are cheap to try.
# --------------------------------------------------------------------------
class Geo:
    """Local metric frame shared by every head."""

    def __init__(self, gps):
        gps = np.asarray(gps, dtype=np.float64)
        self.origin = gps.mean(0)
        self.scale = math.radians(1) * EARTH_RADIUS_M * np.array(
            [1.0, math.cos(math.radians(self.origin[0]))]
        )

    def to_xy(self, gps):
        return (np.asarray(gps, dtype=np.float64) - self.origin) * self.scale

    def to_gps(self, xy):
        return np.asarray(xy, dtype=np.float64) / self.scale + self.origin


def source_weights(source):
    """Split each original's unit weight across its views; mean weight one."""
    _, inverse, counts = np.unique(source, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return weights / weights.mean()


def fit_krr(gram, xy, weights, width=0.02, ridge=1.0):
    """gram: [N, N] cosine similarities (float64).  Returns [N, 3] coefficients."""
    kernel = np.exp((gram - 1.0) / width)
    np.fill_diagonal(kernel, 1.0)
    kernel[np.diag_indices_from(kernel)] += ridge / weights
    targets = np.concatenate([xy, np.ones((len(xy), 1))], axis=1)
    chol = torch.linalg.cholesky(torch.from_numpy(kernel))
    return torch.cholesky_solve(torch.from_numpy(targets), chol).numpy()


def predict_krr(similarity, coefficients, xy, width=0.02, return_mass=False):
    """similarity: [Q, N] cosines.  Normalised KRR with the Nadaraya-Watson fallback."""
    kernel = np.exp((similarity - similarity.max(1, keepdims=True)) / width)
    fitted = kernel @ coefficients
    mass = fitted[:, 2:3]
    fallback = (kernel @ xy) / kernel.sum(1, keepdims=True)
    out = np.where(mass > 1e-7, fitted[:, :2] / np.maximum(mass, 1e-7), fallback)
    return (out, mass[:, 0]) if return_mass else out


def cosine(a, b, chunk=1024):
    """[A, D] x [B, D] -> float64 [A, B] without materialising float64 inputs."""
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    return torch.cat([(x @ b.T).double() for x in a.split(chunk)]).numpy()
