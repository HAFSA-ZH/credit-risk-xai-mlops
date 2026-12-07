
import numpy as np
import pytest

from monitoring.psi_utils import create_bins, calculate_psi


def test_create_bins_returns_valid_boundaries():
    reference = np.linspace(0, 1, 1000)

    bins = create_bins(reference, n_bins=10)

    assert len(bins) >= 4
    assert np.isneginf(bins[0])
    assert np.isposinf(bins[-1])
    assert np.all(np.diff(bins) > 0)


def test_create_bins_with_constant_values():
    reference = np.ones(100) * 5

    bins = create_bins(reference)

    assert len(bins) == 4
    assert np.isneginf(bins[0])
    assert np.isposinf(bins[-1])
    assert np.all(np.diff(bins) > 0)


def test_psi_is_zero_for_identical_distributions():
    reference = np.linspace(0, 1, 1000)
    production = reference.copy()

    psi = calculate_psi(reference, production)

    assert psi == pytest.approx(0.0, abs=1e-10)


def test_psi_detects_distribution_drift():
    reference = np.linspace(0, 1, 1000)
    production = np.linspace(5, 6, 1000)

    psi = calculate_psi(reference, production)

    assert psi > 0.20


def test_psi_ignores_nan_and_infinite_values():
    reference = [1, 2, 3, np.nan, np.inf]
    production = [1, 2, 3]

    psi = calculate_psi(reference, production)

    assert psi == pytest.approx(0.0, abs=1e-10)


def test_psi_rejects_empty_data():
    with pytest.raises(ValueError):
        calculate_psi([], [1, 2, 3])

    with pytest.raises(ValueError):
        calculate_psi([1, 2, 3], [])


def test_psi_handles_constant_distributions():
    reference = np.ones(100) * 5
    production = np.ones(100) * 5

    psi = calculate_psi(reference, production)

    assert psi == pytest.approx(0.0, abs=1e-10)
