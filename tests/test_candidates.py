"""Candidate directions against configuration-space and dense references."""
import numpy as np
from cpmps import Model, combine, gram, select
from cpmps.candidates import KCM, candidates, product_candidates
from cpmps.contractions import FieldOperators, device, tensor
from cpmps.reference import dense_generator, principal_states
from cpmps.ritz import low_gram
from cpmps.states import product

KCM_MODELS = [
    Model("fa", 2, 2),
    Model("fa", 3, 2),
    Model("east", 3, 2),
    Model("fa", 2, 3),
    Model("east", 2, 3),
    Model("fa", 3, 2, 0.3),
]


def rayleigh(frame, ops):
    """Ritz value of a single-state frame."""
    return (gram(frame, ops.shifted, channels=ops.linear) / gram(frame))[0, 0] + ops.shift


def test_low_escape_candidate_matches_its_configuration_moments():
    dev = device("cpu")
    for model in KCM_MODELS:
        s = 0.05
        ops = FieldOperators(model.mpo(s), dev)
        (candidate,), record = candidates(model, s, dev, cap=64)
        norm, mean, variance, low = record["reference"]
        assert abs(norm - 1.0) < 1e-12 and record["configurations"] <= 64
        assert record["shells"][0] == 1 and len(record["shells"]) >= 2
        spectrum = np.linalg.eigvalsh(dense_generator(model, s))
        # Variational inside the restricted set: never above the exact principal value.
        assert spectrum[0] - 1e-12 <= record["restricted_theta"] <= spectrum[-1] + 1e-12
        S, H = gram(candidate), gram(candidate, ops.shifted, channels=ops.linear)
        HH, P = gram(candidate, ops.shifted, True, channels=ops.squared), low_gram(candidate)
        assert abs(S[0, 0] - norm) < 1e-11
        assert abs(H[0, 0] - mean) < 1e-10
        assert (
            abs(HH[0, 0] - mean**2 - variance) < 2e-10
        )  # the weight outside the support included
        assert abs(P[0, 0] - low) < 1e-12
        assert rayleigh(candidate, ops) == pytest_approx(record["restricted_theta"])


def pytest_approx(value):
    import pytest

    return pytest.approx(value, abs=1e-12)


def test_rules_reproduce_the_dense_generator():
    for model in KCM_MODELS[:5]:
        s = 0.2
        rules = KCM(model, s)
        assembled = np.zeros((2**model.n, 2**model.n))
        for column in range(2**model.n):
            for row, value in rules.action({column: 1.0}).items():
                assembled[row, column] = value
        assert np.max(abs(assembled - dense_generator(model, s))) < 2e-13


def test_reflection_is_a_symmetry():
    for model in KCM_MODELS[:5]:
        rules = KCM(model, 0.1)
        for state in range(2**model.n):
            mirrored = rules.mirror(state)
            assert rules.mirror(mirrored) == state
            assert rules.escape(mirrored) == rules.escape(state)


def test_product_candidates_of_the_exclusion_process():
    dev = device("cpu")
    for model in (Model("ssep", 2, 2), Model("ssep", 3, 2), Model("ssep", 2, 3)):
        for s in (0.0, 0.3, 2.0):
            states = product_candidates(model, s)
            if not states:
                continue  # the uniform state is the best product state
            theta = principal_states(dense_generator(model, s))[0][0]
            ops = FieldOperators(model.mpo(s), dev)
            for state in states:
                frame = [tensor(site, dev) for site in state]
                assert rayleigh(frame, ops) <= theta + 1e-12  # variational
            a, b = states  # particle-hole partners
            assert all(np.allclose(x, y[:, ::-1]) for x, y in zip(a, b))


def test_enrichment_improves_a_trapped_coupler():
    dev = device("cpu")
    model, s = Model("fa", 3, 2), 0.3
    ops = FieldOperators(model.mpo(s), dev)
    theta = principal_states(dense_generator(model, s))[0][0]
    trapped = combine(product([[1.0, 1.0]] * model.n, dev), product([[1.0, 0.6]] * model.n, dev))
    (candidate,), _ = candidates(model, s, dev, cap=64)
    before, _ = select(trapped, ops)
    after, energies = select(combine(trapped, candidate), ops)
    assert -energies[0] <= theta + 1e-12  # variational
    assert -energies[0] >= -before_energy(trapped, ops) - 1e-12
    assert -energies[0] > rayleigh(product([[1.0, 1.0]] * model.n, dev), ops) + 1e-6


def before_energy(frame, ops):
    _, energies = select(frame, ops)
    return energies[0]
