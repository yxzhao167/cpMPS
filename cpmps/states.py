"""Starting states for the two columns."""
from math import sqrt

import numpy as np
import torch

from .contractions import gram, tensor
from .ritz import combine

PLUS = np.array([1.0, 1.0]) / sqrt(2)
MINUS = np.array([1.0, -1.0]) / sqrt(2)


def uniform(n, device):
    """The uniform product state: one (1, 2, 1) tensor per site."""
    return [tensor(PLUS.reshape(1, 2, 1), device) for _ in range(n)]


def product(vectors, device):
    """A product state from one local two-component vector per site."""
    return [tensor(np.asarray(v).reshape(1, 2, 1), device) for v in vectors]


def kcm_seed(n, device, seed=12345, bond=8):
    """Uniform product state and a random state orthogonal to it.

    The random target has bond dimension at most ``bond``.  Both targets are
    orthonormalized from the right, so their overlap matrix is the identity.  The active
    phase is the uniform state; the second target leaves room for the other phase.
    """
    rng = np.random.default_rng(seed)
    bonds = [min(bond, 2 ** min(j, n - j)) for j in range(n + 1)]
    frame = []
    for j in range(n):
        l, r = bonds[j : j + 2]
        q, _ = np.linalg.qr(rng.normal(size=(2 * r, l)))
        rand = q.T.reshape(l, 2, r)
        x = np.zeros((1 + l, 2, 1 + r if j < n - 1 else 1))
        x[:1, :, :1] = PLUS.reshape(1, 2, 1)
        if j < n - 1:
            x[1:, :, 1:] = rand
        else:
            x[1:, :, :] = rand
        frame.append(tensor(x, device))
    for j in range(n - 1, 0, -1):
        x = frame[j]
        q, r = torch.linalg.qr(x.reshape(len(x), -1).T)
        frame[j] = q.T.reshape(-1, 2, x.shape[-1])
        frame[j - 1] = frame[j - 1] @ r.T
    u, v = frame[0].flatten(1)
    u = u / torch.linalg.vector_norm(u)
    v = v - u * (u @ v)
    v = v / torch.linalg.vector_norm(v)
    frame[0] = torch.stack((u, v)).reshape_as(frame[0])
    overlaps = gram(frame, ket=uniform(n, device)).ravel()
    if (
        np.max(abs(gram(frame) - np.eye(2))) > 1e-10
        or abs(abs(overlaps[0]) - 1) > 1e-10
        or abs(overlaps[1]) > 1e-10
    ):
        raise ValueError("the seed frame is not orthonormal")
    return frame


def slowest_mode(model):
    """Particle-hole odd slowest diffusion mode at zero bias.

    In two dimensions this is the lowest eigenvalue problem of the discrete Laplacian
    with one sink per boundary site; in three dimensions the lowest Dirichlet sine mode
    of the cube is used.
    """
    n, L = model.n, model.L
    if model.dim == 2:
        laplacian = np.zeros((n, n))
        for i, j in model.edges:
            laplacian[i, i] += 1
            laplacian[j, j] += 1
            laplacian[i, j] -= 1
            laplacian[j, i] -= 1
        boundary = np.flatnonzero(model.reservoirs)
        laplacian[boundary, boundary] += 1
        return np.linalg.eigh(laplacian)[1][:, 0]
    sine = np.sin(np.pi * np.arange(1, L + 1) / (L + 1))
    mode = sine if model.dim == 1 else np.einsum("i,j,k->ijk", sine, sine, sine).ravel()
    return mode / np.linalg.norm(mode)


def ssep_seed(model, device):
    """Uniform product state and the particle-hole odd slowest diffusion mode.

    The inactive phase of the exclusion process is a symmetric superposition of the two
    pure phases; the odd mode is the second target that can carry it.
    """
    n = model.n
    odd = []
    for i, weight in enumerate(slowest_mode(model)):
        core = np.zeros((2, 2, 2))
        core[0, :, 0] = PLUS
        core[1, :, 1] = PLUS
        core[0, :, 1] = weight * MINUS
        if i == 0:
            core = core[:1]
        if i == n - 1:
            core = core[:, :, 1:]
        odd.append(tensor(core, device))
    return combine(uniform(n, device), odd)


def seed(model, device, seed=12345):
    """Default coupler starting frame of ``model``."""
    if model.name == "ssep":
        return ssep_seed(model, device)
    if model.exclude_empty:
        # Equilibrium amplitudes conditioned on at least one excitation.
        a = np.zeros((2, 2, 2))
        a[0, 0, 0] = a[1, 0, 1] = sqrt(1 - model.c)
        a[0, 1, 1] = a[1, 1, 1] = sqrt(model.c)
        cores = [a[:1], *([a] * (model.n - 2)), a[:, :, 1:]]
        eq = [tensor(x, device) for x in cores]
        eq[0] = eq[0] / sqrt(-np.expm1(model.n * np.log1p(-model.c)))
        return combine(eq, product([[0.0, 1.0]] + [[1.0, 0.0]] * (model.n - 1), device))
    return kcm_seed(model.n, device, seed)
