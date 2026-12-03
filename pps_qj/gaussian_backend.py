"""Continuous-time Gaussian evolution on an open, bond-monitored fermion chain."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.linalg.blas import zherk
from scipy.optimize import brentq


def bond_jump_pair(bond: int) -> tuple[int, int]:
    """Return the 0-indexed Majorana pair for bond `bond`."""
    return 2 * bond, 2 * bond + 3


def neel_covariance(L: int) -> np.ndarray:
    """Majorana covariance of the |up,down,up,...> product state."""
    gamma = np.zeros((2 * L, 2 * L), dtype=np.float64)
    for site in range(L):
        a = 2 * site
        b = a + 1
        sign = 1.0 if site % 2 == 0 else -1.0
        gamma[a, b] = sign
        gamma[b, a] = -sign
    return gamma


def covariance_from_orbitals(orbitals: np.ndarray) -> np.ndarray:
    """Form the real antisymmetric Majorana covariance from occupied columns."""
    n = orbitals.shape[0]
    gamma = 1j * (2.0 * (orbitals @ orbitals.conj().T) - np.eye(n))
    gamma = np.real_if_close(gamma, tol=1_000.0)
    gamma = np.asarray(gamma.real, dtype=np.float64)
    return 0.5 * (gamma - gamma.T)


def orbitals_from_covariance(covariance: np.ndarray) -> np.ndarray:
    """Choose an orthonormal basis for the lower half of the spectrum of iΓ."""
    Gamma = np.asarray(covariance, dtype=np.float64)
    n = Gamma.shape[0]
    L = n // 2
    values, vectors = np.linalg.eigh(1j * Gamma)
    order = np.argsort(values.real)
    orbitals = vectors[:, order[:L]]
    orbitals, _ = np.linalg.qr(orbitals, mode="reduced")
    return np.asarray(orbitals, dtype=np.complex128)


def _apply_householder_right(Vfull: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Return ``U @ Q`` where ``Vfull = Q R`` (full QR) of the FULL-RANK ``M x r``
    matrix ``Vfull``, applying the ``r`` Householder reflectors directly to ``U``
    (cost ``O(N*M*r)``) instead of forming the ``M x M`` matrix ``Q`` (``O(L^3)``).
    ``Vfull`` must be full column rank ``r`` (the caller passes the leading ``r``
    left singular vectors of the overlap matrix, which guarantees this).
    """
    M, r = Vfull.shape
    qr_h, tau = qr(Vfull, mode="raw")[0]
    Uout = U.copy()
    for i in range(r):
        if abs(tau[i]) < 1e-300:
            continue
        v = np.zeros(M, dtype=np.complex128)
        v[i] = 1.0
        v[i + 1 :] = qr_h[i + 1 :, i]
        Uout = Uout - tau[i] * np.outer(Uout @ v, v.conj())
    return Uout


def apply_projective_jump(
    covariance: np.ndarray,
    jump_pair: tuple[int, int],
) -> tuple[float, np.ndarray]:
    """Return the probability of the indicated projection and its normalized covariance."""
    Gamma = np.asarray(covariance, dtype=np.float64)
    a, b = jump_pair
    sigma = float(Gamma[a, b])
    denom = 1.0 - sigma
    q = 0.5 * denom
    if denom <= 1e-14:
        raise ValueError("Jump probability is numerically zero")

    u = Gamma[:, a].copy()
    v = Gamma[:, b].copy()
    keep_mask = np.ones(Gamma.shape[0], dtype=bool)
    keep_mask[a] = False
    keep_mask[b] = False
    keep = np.flatnonzero(keep_mask)

    gamma_new = Gamma.copy()
    gamma_new[np.ix_(keep, keep)] += (
        np.outer(u[keep], v[keep]) - np.outer(v[keep], u[keep])
    ) / denom
    gamma_new[a, :] = 0.0
    gamma_new[:, a] = 0.0
    gamma_new[b, :] = 0.0
    gamma_new[:, b] = 0.0
    gamma_new[a, b] = -1.0
    gamma_new[b, a] = 1.0
    gamma_new = 0.5 * (gamma_new - gamma_new.T)
    return float(np.clip(q, 0.0, 1.0)), gamma_new


def _lowrank_jump_orbital_update(
    orbitals: np.ndarray,
    covariance: np.ndarray,
    jump_pair: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Update the occupied orbitals after measuring a bond.

    The covariance update acts in the span of the two measured Majoranas
    and their covariance columns. Rotate the occupied basis to isolate its
    overlap with that span. Keep the unaffected columns and diagonalize
    the post-measurement projector in the remaining active subspace.
    """
    a, b = jump_pair
    N = covariance.shape[0]
    _, Gp = apply_projective_jump(covariance, jump_pair)
    ea = np.zeros(N)
    ea[a] = 1.0
    eb = np.zeros(N)
    eb[b] = 1.0
    W = np.column_stack([ea, eb, covariance[:, a], covariance[:, b]]).astype(np.complex128)
    Uw, sw, _ = np.linalg.svd(W, full_matrices=False)
    kw = int(np.sum(sw > 1e-9 * sw[0])) if sw[0] > 0 else 0
    Qw = Uw[:, :kw]
    A = orbitals.conj().T @ Qw
    Ua_s, sa, _ = np.linalg.svd(A, full_matrices=False)
    r = int(np.sum(sa > 1e-9 * max(sa[0], 1e-300))) if (sa.size and sa[0] > 0) else 0
    if r == 0:
        return orbitals.copy(), Gp
    Urot = _apply_householder_right(Ua_s[:, :r], orbitals)
    U_aff = Urot[:, :r]
    U_keep = Urot[:, r:]
    E = Qw - orbitals @ A
    Ue, se, _ = np.linalg.svd(E, full_matrices=False)
    ke = int(np.sum(se > 1e-9 * max(se[0], 1e-300))) if (se.size and se[0] > 0) else 0
    K = np.column_stack([U_aff, Ue[:, :ke]])
    Hs = 0.5 * (K.conj().T @ K - 1j * (K.conj().T @ (Gp @ K)))
    Hs = 0.5 * (Hs + Hs.conj().T)
    evals_s, evecs_s = np.linalg.eigh(Hs)
    occ = np.argsort(np.abs(evals_s - 1.0))[:r]
    orbitals_new = np.column_stack([U_keep, K @ evecs_s[:, occ]])
    return orbitals_new, Gp


def majorana_hamiltonian_generator(L: int, w: float) -> np.ndarray:
    """Construct the real hopping generator on 2L Majoranas with open ends."""
    h = np.zeros((2 * L, 2 * L), dtype=np.float64)
    for bond in range(L - 1):
        a, b = bond_jump_pair(bond)
        c = 2 * bond + 1
        d = 2 * bond + 2
        h[a, b] = w
        h[b, a] = -w
        h[c, d] = -w
        h[d, c] = w
    return h


def effective_generator(L: int, w: float, alpha: float) -> np.ndarray:
    """Add the bond-monitoring contribution to the no-click generator."""
    h_eff = np.asarray(majorana_hamiltonian_generator(L, w), dtype=np.complex128)
    for bond in range(L - 1):
        a, b = bond_jump_pair(bond)
        h_eff[a, b] -= 1j * alpha
        h_eff[b, a] += 1j * alpha
    return h_eff


@dataclass
class SpectralBlock:
    sites: np.ndarray
    modes: slice
    vectors: np.ndarray
    inverse: np.ndarray


@dataclass
class Chain:
    """Spectral factors of the physical no-click generator, shared by every clone."""

    alpha: float
    bonds: tuple
    left: np.ndarray
    right: np.ndarray
    eigenvalues: np.ndarray
    blocks: list[SpectralBlock]

    @classmethod
    def build(cls, size, coupling):
        h = effective_generator(size, w=1.0 - coupling, alpha=coupling)
        # Disconnected Majorana chains evolve independently. At either endpoint
        # of the coupling range the generator can split into smaller blocks.
        unseen = set(range(2 * size))
        blocks = []
        eigenvalues = np.empty(2 * size, dtype=np.complex128)
        start = 0
        while unseen:
            stack = [min(unseen)]
            group = []
            while stack:
                site = stack.pop()
                if site in unseen:
                    unseen.remove(site)
                    group.append(site)
                    stack.extend(np.flatnonzero((h[site] != 0) | (h[:, site] != 0)))
            sites = np.array(sorted(group), dtype=np.intp)
            modes = slice(start, start + len(sites))
            values, vectors = np.linalg.eig(h[np.ix_(sites, sites)])
            eigenvalues[modes] = values
            blocks.append(SpectralBlock(sites, modes, vectors, np.linalg.inv(vectors)))
            start = modes.stop
        bonds = tuple(bond_jump_pair(j) for j in range(size - 1))
        left, right = np.array(bonds, dtype=np.intp).T
        return cls(coupling, bonds, left, right, eigenvalues, blocks)

    def coefficients(self, orbitals):
        """Express occupied orbitals in the eigenbasis of the no-click generator."""
        result = np.empty_like(orbitals)
        for block in self.blocks:
            result[block.modes] = block.inverse @ orbitals[block.sites]
        return result

    def propagate(self, coefficients, time):
        """Return the unnormalized orbitals after a no-click interval."""
        modes = np.exp(self.eigenvalues * time)[:, None] * coefficients
        result = np.empty_like(modes)
        for block in self.blocks:
            result[block.sites] = block.vectors @ modes[block.modes]
        return result


@dataclass
class State:
    covariance: np.ndarray
    orbitals: np.ndarray
    jumps_since_refresh: int = 0


def evolve_window(chain, state, duration, zeta, rng):
    """Evolve one clone and return its state and integrated physical jump rate."""
    elapsed = 0.0
    hazard = 0.0
    covariance, orbitals = state.covariance, state.orbitals
    jumps_since_refresh = state.jumps_since_refresh
    while elapsed < duration:
        remaining = duration - elapsed
        uniform = float(rng.uniform(0.0, 1.0))
        # The guide multiplies the physical rate by zeta, so its survival
        # probability is S(t)**zeta. Invert S(t) at this adjusted threshold.
        threshold = uniform if zeta == 1.0 else max(uniform ** (1.0 / zeta), 1e-300)
        coefficients = chain.coefficients(orbitals)
        cached_time = factor = propagated = None

        def survival(time):
            nonlocal cached_time, factor, propagated
            if time <= 0.0:
                return 1.0
            propagated = chain.propagate(coefficients, time)
            gram = zherk(1.0, np.asfortranarray(propagated), trans=2, lower=1)
            cached_time = time
            try:
                factor = np.linalg.cholesky(gram)
                log_volume = float(np.sum(np.log(np.abs(np.diag(factor)))))
            except np.linalg.LinAlgError:
                # HERK fills only the lower triangle. Restore the full Hermitian
                # matrix for the determinant if Cholesky loses positive definiteness.
                factor = None
                full_gram = np.tril(gram) + np.tril(gram, -1).conj().T
                sign, logdet = np.linalg.slogdet(full_gram)
                if sign <= 0 or not np.isfinite(logdet):
                    return 0.0
                log_volume = 0.5 * logdet
            return float(np.exp(log_volume - chain.alpha * len(chain.bonds) * time))

        end_survival = survival(remaining)
        has_jump = end_survival < threshold
        if has_jump:
            time = brentq(
                lambda t: (end_survival if t == remaining else survival(t)) - threshold,
                0.0,
                remaining,
                xtol=1e-6,
                maxiter=50,
            )
            if cached_time != time:
                survival(time)
            hazard -= np.log(threshold)
        else:
            time = remaining
            hazard -= np.log(max(end_survival, 1e-300))

        # Y (Y†Y)^(-1/2) and the triangular normalization below span the
        # same occupied subspace. Reuse the factor calculated at this time.
        if factor is None or cached_time != time:
            orbitals, _ = np.linalg.qr(chain.propagate(coefficients, time), mode="reduced")
        else:
            orbitals = solve_triangular(factor.conj(), propagated.T, lower=True).T
        covariance = covariance_from_orbitals(orbitals)
        if not has_jump:
            break

        elapsed += time
        probabilities = np.clip(0.5 * (1.0 - covariance[chain.left, chain.right]), 0.0, 1.0)
        total = probabilities.sum()
        if total < 1e-15:
            break
        probabilities /= total
        channel = int(rng.choice(len(chain.bonds), p=probabilities))
        orbitals, covariance = _lowrank_jump_orbital_update(
            orbitals, covariance, chain.bonds[channel]
        )
        jumps_since_refresh += 1
        if jumps_since_refresh == 100:
            # Periodically rebuild the orbital basis to limit roundoff over repeated jumps.
            orbitals = orbitals_from_covariance(covariance)
            jumps_since_refresh = 0

    return State(covariance, orbitals, jumps_since_refresh), hazard
