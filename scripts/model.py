"""DINOv2 + SALAD and a normalized Gaussian kernel ridge GPS head.

SALAD by Sergio Izquierdo and Javier Civera (GPL-3.0).
https://github.com/serizba/salad/tree/6aede13a3f6c25750bf7fde10209c06cb73060bb
https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt
"""

import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints" / "dino_salad.ckpt"
SHA256 = "6b3f1720954293e83da6966c5cfcfc6713200d7fefadcca76fc51aeb80b3cada"
WIDTH, HEADS = 768, 12
FEATURE_DIM = 8448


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
        grid = self.pos_embed[:, 1:].reshape(1, 37, 37, WIDTH).permute(0, 3, 1, 2)
        grid = F.interpolate(
            grid.float(),
            scale_factor=(16.1 / 37, 16.1 / 37),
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
        scene = F.normalize(self.token_features(tokens[:, 0]), dim=1)
        patches = tokens[:, 1:].transpose(1, 2).reshape(-1, WIDTH, 16, 16)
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
        if images.ndim != 4 or images.shape[1:] != (3, 224, 224):
            raise ValueError(
                f"Expected normalized RGB [N, 3, 224, 224], got {tuple(images.shape)}"
            )
        return self.aggregator(self.backbone["model"](images))


def load_encoder(weights=None):
    """Load the verified authors' checkpoint from the default or supplied path."""
    weights = WEIGHTS if weights is None else Path(weights)
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("SALAD v1.0.0 checkpoint SHA-256 mismatch")
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        model = SaladEncoder()
    model.load_state_dict(state, strict=True, assign=True)
    return model.requires_grad_(False).eval()


class Model(nn.Module):
    def __init__(self, weights_path=None, *, encoder=None):
        super().__init__()
        if encoder is None:
            encoder = SaladEncoder()
            if torch.get_num_threads() > 6:
                torch.set_num_threads(6)
            # The course loader filters by shape before calling load_state_dict.
            checkpoint = Path(__file__).with_name("model.pth")
            if weights_path is not None and Path(weights_path).is_file():
                checkpoint = Path(weights_path)
            if not checkpoint.is_file():
                checkpoint = Path(__file__).resolve().parents[1] / "outputs/joint/model.pth"
            count = 4531  # 84 panoramas x 48 views + 499 photos in the current run
            if checkpoint.is_file():
                metadata = torch.load(
                    checkpoint, map_location="meta", mmap=True, weights_only=True
                )
                count = len(metadata["reference_features"])
        else:
            count = 0
        self.encoder = encoder.requires_grad_(False)
        self.register_buffer(
            "reference_features", torch.empty(count, FEATURE_DIM, dtype=torch.float32)
        )
        self.register_buffer("coefficients", torch.empty(count, 3, dtype=torch.float64))
        self.register_buffer("targets", torch.empty(count, 3, dtype=torch.float64))
        self.register_buffer("origin_degrees", torch.empty(2, dtype=torch.float64))
        self.register_buffer("meters_per_degree", torch.empty(2, dtype=torch.float64))
        self.register_buffer("kernel_width", torch.tensor(0.02, dtype=torch.float64))
        self.register_buffer(
            "_rgb_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_rgb_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.eval()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        refs = state_dict.get("reference_features")
        if refs is not None and len(refs) != len(self.reference_features):
            count = len(refs)
            self.reference_features = self.reference_features.new_empty(
                (count, FEATURE_DIM)
            )
            self.coefficients = self.coefficients.new_empty((count, 3))
            self.targets = self.targets.new_empty((count, 3))
        elif refs is None and "kernel_width" in state_dict:
            raise ValueError(
                "Incomplete GPS head. Place the matching model.pth beside model.py."
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @torch.inference_mode()
    def encode(self, pixels):
        if pixels.dtype != torch.uint8 or pixels.shape[1:] != (3, 224, 224):
            raise ValueError("Expected uint8 RGB [N, 3, 224, 224]")
        pixels = pixels.to(self._rgb_mean.device, dtype=torch.float32)
        normalized = ((pixels / 255 - self._rgb_mean) / self._rgb_std).contiguous()
        return self.encoder(normalized)

    def predict_descriptors(self, descriptors):
        similarity = (descriptors @ self.reference_features.T).double()
        kernel = (
            (similarity - similarity.amax(dim=1, keepdim=True)) / self.kernel_width
        ).exp()
        fitted = kernel @ self.coefficients
        mass = fitted[:, 2:3]
        fallback = (kernel @ self.targets[:, :2]) / kernel.sum(dim=1, keepdim=True)
        offsets = torch.where(
            mass > 1e-7, fitted[:, :2] / mass.clamp_min(1e-7), fallback
        )
        return offsets / self.meters_per_degree + self.origin_degrees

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
        return torch.cat(
            [self.predict_descriptors(self.encode(pixels)) for pixels in batch.split(8)]
        )

    def predict(self, batch):
        return self(batch)


def get_model():
    return Model()
