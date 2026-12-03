"""Conditional mutual information of four consecutive equal quarters, in bits."""

import numpy as np


def subsystem_entropy(covariances, indices):
    """Evaluate the Gaussian von Neumann entropy for each covariance in a batch."""
    sub = covariances[:, indices[:, None], indices[None, :]]
    eigenvalues = np.linalg.eigvalsh(1j * sub)
    if not np.isfinite(eigenvalues).all() or np.max(np.abs(eigenvalues)) > 1.0 + 1e-7:
        raise ValueError("Invalid subsystem covariance spectrum")
    # Eigenvalues of iΓ come in ±ν pairs. Each positive member contributes
    # the binary entropy at probabilities (1±ν)/2.
    nu = np.clip(np.abs(eigenvalues[:, len(indices) // 2 :]), 0.0, 1.0)
    plus = np.clip(0.5 * (1.0 + nu), 1e-15, 1.0 - 1e-15)
    minus = np.clip(0.5 * (1.0 - nu), 1e-15, 1.0 - 1e-15)
    return -np.sum(plus * np.log2(plus) + minus * np.log2(minus), axis=-1)


def clone_cmi(states, size):
    """Return one I(A:C|B) per clone. Batch the diagonalizations to bound memory."""
    quarter = size // 2  # two Majoranas per physical site
    sites = np.arange(2 * size)
    ab, bc = sites[: 2 * quarter], sites[quarter : 3 * quarter]
    b, abc = sites[quarter : 2 * quarter], sites[: 3 * quarter]
    cmi = np.empty(len(states))
    for start in range(0, len(states), 64):
        batch = np.array([s.covariance for s in states[start : start + 64]])
        if np.max(np.abs(batch + batch.swapaxes(1, 2))) > 1e-7:
            raise ValueError("Covariance must be antisymmetric")
        cmi[start : start + len(batch)] = (
            subsystem_entropy(batch, ab)
            + subsystem_entropy(batch, bc)
            - subsystem_entropy(batch, b)
            - subsystem_entropy(batch, abc)
        )
    return cmi
