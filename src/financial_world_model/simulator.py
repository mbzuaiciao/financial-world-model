"""The fixed weekly linear Gaussian world in docs/mathematical-foundations.md.

No fitting, preprocessing, split construction, or portfolio calculations.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


A = np.diag([0.95, 0.50])
Q = np.diag([0.0975, 0.75])
C = np.array([100.0, 0.0, 0.0])
H = np.array([[30.0, 30.0], [1.0, 0.2], [0.2, 1.0]])
R = np.diag([9.0, 0.0625, 0.0625])
for _parameter in (A, Q, C, H, R):
    _parameter.setflags(write=False)

SCENARIO_NAMES = ("fundamental", "liquidity")


@dataclass(frozen=True)
class Histories:
    """Explicit data boundary; only observations may feed future ordinary models.

    observations: float64 (N, T, 3), ordered (spread in bp, equity-stress
        proxy, bid-ask-stress proxy). Both proxies use standardized proxy units.
    evaluation_only_states: float64 (N, T, 2), ordered (fundamental, liquidity),
        dimensionless state units. Reserved for evaluation or labeled oracles.

    Naming separates the arrays; this is not an access-control mechanism.
    """

    observations: NDArray[np.float64]
    evaluation_only_states: NDArray[np.float64]


def generate_histories(n_histories: int, n_observations: int, *, seed: int) -> Histories:
    """Generate stationary independent histories using per-history spawned PCG64.

    T = n_observations includes t=0: T=100 means weeks 0 through 99.
    Each call starts a new SeedSequence(seed) and spawns N children in order.
    For each child, draw q0 ~ N(0,I), draw measurement error for y0, then
    alternate transition innovation and observation error for weeks 1..T-1.
    Same arguments reproduce the same arrays in the pinned environment.
    Reusing a root intentionally repeats histories; use separate split roots.
    No global RNG is used and negative spreads are not clipped.
    """
    for name, value, minimum in (("n_histories", n_histories, 1),
                                 ("n_observations", n_observations, 1),
                                 ("seed", seed, 0)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}")

    states = np.empty((n_histories, n_observations, 2), dtype=np.float64)
    observations = np.empty((n_histories, n_observations, 3), dtype=np.float64)
    process_sd = np.sqrt(np.diag(Q))
    observation_sd = np.sqrt(np.diag(R))
    for i, child in enumerate(np.random.SeedSequence(seed).spawn(n_histories)):
        rng = np.random.Generator(np.random.PCG64(child))
        states[i, 0] = rng.standard_normal(2)
        observations[i, 0] = C + H @ states[i, 0] + observation_sd * rng.standard_normal(3)
        for t in range(1, n_observations):
            states[i, t] = A @ states[i, t - 1] + process_sd * rng.standard_normal(2)
            observations[i, t] = C + H @ states[i, t] + observation_sd * rng.standard_normal(3)
    return Histories(observations=observations, evaluation_only_states=states)


def deterministic_scenarios() -> Histories:
    """Zero-noise unit displacements over weeks 0..12, not stationary samples.

    N=2 in SCENARIO_NAMES order: fundamental q0=(1,0), liquidity q0=(0,1).
    The same A, H and C generate both state and observation mean paths.
    """
    states = np.empty((2, 13, 2), dtype=np.float64)
    states[:, 0] = np.eye(2)
    for t in range(1, 13):
        states[:, t] = states[:, t - 1] @ A.T
    return Histories(observations=C + states @ H.T, evaluation_only_states=states)
