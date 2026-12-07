
import numpy as np

# Configuration
N_BINS = 10
EPSILON = 1e-6


def create_bins(reference_values, n_bins=10):
    reference_values = np.asarray(
        reference_values,
        dtype=float
    )

    minimum = np.min(reference_values)
    maximum = np.max(reference_values)

    # Cas particulier : reference constante
    if minimum == maximum:
        delta = max(
            abs(minimum) * 1e-6,
            1e-6
        )

        return np.array([
            -np.inf,
            minimum - delta,
            minimum + delta,
            np.inf
        ])

    # Quantiles de reference
    quantiles = np.linspace(
        0,
        1,
        n_bins + 1
    )

    edges = np.unique(
        np.quantile(reference_values, quantiles)
    )

    # Repartition lineaire si les quantiles sont repetitifs
    if len(edges) < 4:
        edges = np.linspace(
            minimum,
            maximum,
            n_bins + 1
        )
        edges = np.unique(edges)

    edges[0] = -np.inf
    edges[-1] = np.inf

    return edges


def calculate_psi(reference, production):
    reference = np.asarray(reference, dtype=float)
    production = np.asarray(production, dtype=float)

    # Supprimer NaN et valeurs infinies
    reference = reference[np.isfinite(reference)]
    production = production[np.isfinite(production)]

    if len(reference) == 0 or len(production) == 0:
        raise ValueError(
            "Donnees insuffisantes pour calculer le PSI."
        )

    # Bins definis sur la reference
    bins = create_bins(reference, N_BINS)

    reference_counts, _ = np.histogram(
        reference,
        bins=bins
    )

    production_counts, _ = np.histogram(
        production,
        bins=bins
    )

    # Frequences avec epsilon
    reference_percentages = (
        reference_counts + EPSILON
    ) / (
        reference_counts.sum()
        + EPSILON * len(reference_counts)
    )

    production_percentages = (
        production_counts + EPSILON
    ) / (
        production_counts.sum()
        + EPSILON * len(production_counts)
    )

    # Calcul PSI
    psi = np.sum(
        (
            production_percentages - reference_percentages
        )
        *
        np.log(
            production_percentages / reference_percentages
        )
    )

    return float(psi)
