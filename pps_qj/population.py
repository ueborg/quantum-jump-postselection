"""Guided cloning with systematic selection at the end of each window."""

import numpy as np

from .gaussian_backend import Chain, State, evolve_window, neel_covariance, orbitals_from_covariance
from .measurements import clone_cmi


def observation_schedule(size, coupling, duration, interval):
    """Match each requested time to the first completed window at or after it."""
    nominal_window = 6.0 / max(2.0 * coupling * (size - 1), 1e-6)
    count = max(1, int(np.ceil(duration / nominal_window)))
    window_length = duration / count
    targets = np.arange(interval, duration + 1e-9, interval).tolist()
    if not targets or abs(targets[-1] - duration) > 1e-9:
        targets.append(duration)
    schedule = {}
    for target in targets:
        window = min(count, max(1, int(np.ceil(target / window_length - 1e-12))))
        if window in schedule:
            raise ValueError(
                "Two observation times fall in one cloning window. Increase the observation interval."
            )
        schedule[window] = target
    return count, window_length, schedule


def systematic_parents(weights, rng):
    """Select one parent per equally spaced point with a single uniform offset."""
    count = len(weights)
    cumulative = np.cumsum(weights / weights.sum())
    cumulative[-1] = 1.0
    offset = rng.uniform(0.0, 1.0 / count)
    return np.searchsorted(cumulative, offset + np.arange(count) / count, side="left").clip(
        0, count - 1
    )


def checkpoints(size, coupling, zeta, clones, seed, schedule):
    """Yield the CMI and the running log normalizer at each observation time."""
    count, dt, targets = schedule
    chain = Chain.build(size, coupling)
    covariance = neel_covariance(size)
    initial = State(covariance, orbitals_from_covariance(covariance))
    # evolve_window returns a new state. Children may share a parent's state
    # until their next update, but always use independent random streams.
    states = [initial] * clones
    rng = np.random.default_rng(seed)
    streams = rng.spawn(clones)
    log_normalizer = 0.0

    for window in range(1, count + 1):
        hazards = np.empty(clones)
        for i, stream in enumerate(streams):
            states[i], hazards[i] = evolve_window(chain, states[i], dt, zeta, stream)

        # For c = ζ, the jump-count factors cancel. Only the integrated physical
        # rate contributes to the incremental trajectory weight.
        log_weights = -(1.0 - zeta) * hazards
        maximum = log_weights.max()
        relative = np.exp(log_weights - maximum)
        weights = relative / relative.sum()
        log_normalizer += maximum + np.log(relative.mean())
        target = targets.get(window)
        if target is not None:
            cmi = clone_cmi(states, size)
            pre_cmi = float((weights / weights.sum()) @ cmi)

        if zeta < 1:
            parents = systematic_parents(weights, rng)
            states = [states[i] for i in parents]
            if target is not None:
                cmi = cmi[parents]

        if target is not None:
            equal_weights = np.full(clones, 1.0 / clones)
            yield dict(
                window=window,
                target_time=target,
                time=window * dt,
                pre_CMI=pre_cmi,
                post_CMI=float((equal_weights / equal_weights.sum()) @ cmi),
                log_normalizer=float(log_normalizer),
            )
