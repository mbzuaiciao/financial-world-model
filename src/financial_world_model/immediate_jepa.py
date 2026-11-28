"""EXP-014 only: original fixed training loop with repeated next-observation target.

Original helpers and implementation remain unchanged. No hidden-label input.
"""

from copy import deepcopy
from time import perf_counter

import numpy as np
import torch

from financial_world_model.baselines import ORIGINS
from financial_world_model.jepa import (
    BATCH_SIZE, EPOCHS, TRAINING_SEEDS, Candidate, ChannelScaler, TemporalJEPA,
    context_features, latent_loss,
)


def training_pairs(train_observations, scaler):
    """Context t-3..t, target [y(t+1)] repeated four times, oldest block first."""
    context = context_features(train_observations, scaler)
    next_observation = train_observations[:, ORIGINS + 1]
    target = np.repeat(next_observation[:, :, None, :], 4, axis=2)
    return context.reshape(-1, 12), scaler.transform(target).reshape(-1, 12)


def train_immediate_cpu(train_observations, seed, on_epoch=None, on_initial=None):
    """Exactly the fixed 20-epoch recipe; only observation arrays accepted.

    Unit tests exercise loss/gradient/EMA on toy data, not additional research runs.
    """
    if seed not in TRAINING_SEEDS:
        raise ValueError("EXP-014 permits only seeds 201, 202, 203")
    started = perf_counter()
    torch.manual_seed(seed)
    model = TemporalJEPA().float().cpu()
    if on_initial:
        on_initial(model)  # Verification only, before any optimization.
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
