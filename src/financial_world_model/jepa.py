"""One fixed temporal JEPA-style candidate for EXP-002, CPU only.

Representation fitting accepts observation arrays, never economic state labels.
No validation selection, readout training, or forecast rollout is performed here.
"""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn

from financial_world_model.baselines import ORIGINS, causal_windows


TRAINING_SEEDS = (201, 202, 203)
EPOCHS, BATCH_SIZE = 20, 256


@dataclass(frozen=True)
class ChannelScaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, train_observations):
        mean = train_observations.mean(axis=(0, 1))
        sd = train_observations.std(axis=(0, 1), ddof=0)
        return cls(mean, np.where(sd == 0, 1.0, sd))

    def transform(self, observations):
        return (observations - self.mean) / self.scale


def context_features(observations, scaler):
    windows = causal_windows(observations)
    return scaler.transform(windows).reshape(*windows.shape[:2], 12)


def training_pairs(train_observations, scaler):
    """Disjoint context t−3..t and future target t+1..t+4, origins 3..87."""
    context = context_features(train_observations, scaler)
    target = np.stack([train_observations[:, t+1:t+5] for t in ORIGINS], axis=1)
    return context.reshape(-1, 12), scaler.transform(target).reshape(-1, 12)


class TemporalJEPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 2))
        self.predictor = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 2))
        self.target_encoder = deepcopy(self.encoder).requires_grad_(False)

    @torch.no_grad()
    def update_target(self):
        for target, online in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            target.mul_(0.99).add_(online, alpha=0.01)


def regularizers(z):
    if len(z) < 2:
        raise ValueError("Sample covariance requires a batch of at least two")
    variance = torch.relu(1 - torch.sqrt(z.var(dim=0, correction=0) + 1e-4)).mean()
    centered = z - z.mean(dim=0)
    covariance = centered.T @ centered / (len(z) - 1)
    off_diagonal = covariance - torch.diag(torch.diag(covariance))
    return variance, off_diagonal.square().sum() / z.shape[1]


def latent_loss(model, context, target):
    z = model.encoder(context)
    prediction = model.predictor(z)
    with torch.no_grad():
        target_embedding = model.target_encoder(target)
    prediction_loss = (prediction - target_embedding).square().mean()
    variance, covariance = regularizers(z)
    total = prediction_loss + variance + 0.1 * covariance
    return total, {"total": total, "prediction": prediction_loss,
                   "variance": variance, "covariance": covariance}


@torch.no_grad()
def encode_context(encoder, observations, scaler):
    """Frozen context-only inference; the EMA target/predictor are not used."""
    features = context_features(observations, scaler)
    tensor = torch.from_numpy(features.reshape(-1, 12).astype(np.float32))
    return encoder(tensor).numpy().astype(np.float64).reshape(*features.shape[:2], 2)


@dataclass(frozen=True)
class PCA2:
    center: np.ndarray
    components: np.ndarray

    @classmethod
    def fit(cls, standardized_train_context):
        features = standardized_train_context.reshape(-1, 12)
        center = features.mean(axis=0)
        _, _, vt = np.linalg.svd(features - center, full_matrices=False)
        components = vt[:2].T
        # Deterministic sign convention, no whitening or extra normalization.
        for i in range(2):
            if components[np.argmax(np.abs(components[:, i])), i] < 0:
                components[:, i] *= -1
        return cls(center, components)

    def encode(self, standardized_context):
        return (standardized_context - self.center) @ self.components


def embedding_diagnostics(embeddings):
    values = embeddings.reshape(-1, 2).astype(np.float64)
    centered = values - values.mean(axis=0)
    covariance = centered.T @ centered / len(values)
    eigenvalues = np.linalg.eigvalsh(covariance)
    ratio = float(max(0, eigenvalues[0]) / eigenvalues[-1]) if eigenvalues[-1] > 0 else 0.0
    sd = values.std(axis=0, ddof=0)
    return {"standard_deviations": sd.tolist(), "covariance_eigenvalues": eigenvalues.tolist(),
            "eigenvalue_ratio": ratio, "flagged_near_collapse": bool(sd.min() < 0.1 or ratio < 0.01)}


@dataclass
class Candidate:
    encoder: nn.Module
    random_encoder: nn.Module
    scaler: ChannelScaler
    losses: list
    elapsed_seconds: float
    optimizer_steps: int
    parameter_counts: dict


def train_cpu(train_observations, seed, on_epoch=None):
    """Exactly the fixed 20-epoch recipe; only observation arrays accepted.

    Unit tests exercise loss/gradient/EMA on toy data, not additional research runs.
    """
    if seed not in TRAINING_SEEDS:
        raise ValueError("EXP-002 permits only seeds 201, 202, 203")
    started = perf_counter()
    torch.manual_seed(seed)
    model = TemporalJEPA().float().cpu()
    initial_encoder = deepcopy(model.encoder).eval().requires_grad_(False)
    scaler = ChannelScaler.fit(train_observations)
    context, target = training_pairs(train_observations, scaler)
    context = torch.from_numpy(context.astype(np.float32))
    target = torch.from_numpy(target.astype(np.float32))
    trainable = list(model.encoder.parameters()) + list(model.predictor.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=0.001, weight_decay=0.0001,
                                 betas=(0.9, 0.999), eps=1e-8, foreach=False)
    shuffle = torch.Generator(device="cpu").manual_seed(seed)
    history, steps = [], 0
    for epoch in range(1, EPOCHS + 1):
        permutation = torch.randperm(len(context), generator=shuffle)
        sums = dict.fromkeys(("total", "prediction", "variance", "covariance"), 0.0)
        for start in range(0, len(context), BATCH_SIZE):
            indices = permutation[start:start+BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            loss, components = latent_loss(model, context[indices], target[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: seed {seed}, epoch {epoch}, batch {start}")
            loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in trainable):
                raise FloatingPointError(f"Nonfinite gradient: seed {seed}, epoch {epoch}, batch {start}")
            optimizer.step()
            model.update_target()  # EMA after EVERY optimizer step, including the partial batch.
            steps += 1
            for name, value in components.items():
                sums[name] += value.detach().item() * len(indices)
        record = {"epoch": epoch, **{name: value / len(context) for name, value in sums.items()},
                  "optimizer_steps": steps, "elapsed_seconds": perf_counter() - started}
        history.append(record)
        if on_epoch:
            on_epoch(record)
    encoder = model.encoder.eval().requires_grad_(False)
    return Candidate(encoder, initial_encoder, scaler, history, perf_counter() - started, steps,
                     {"online_encoder": sum(p.numel() for p in encoder.parameters()),
                      "predictor": sum(p.numel() for p in model.predictor.parameters()),
                      "target_encoder": sum(p.numel() for p in model.target_encoder.parameters()),
                      "trainable": sum(p.numel() for p in trainable),
                      "including_target": sum(p.numel() for p in model.parameters())})
