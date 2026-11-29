

import numpy as np
import pandas as pd


def calculate_psi(reference, current, bins=10):
    """
    Calculate Population Stability Index (PSI)
    between a reference and a current numeric feature.
    """

    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if reference.empty or current.empty:
        raise ValueError("Both datasets must contain numeric observations.")

    # Create bin boundaries using reference-data quantiles.
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))

    # Handle features with too few unique values.
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    # Assign both datasets to the same bins.
    reference_bins = pd.cut(
        reference, bins=edges, include_lowest=True
    )
    current_bins = pd.cut(
        current, bins=edges, include_lowest=True
    )

    # Calculate proportions in each bin.
    expected = (
        reference_bins.value_counts(sort=False) / len(reference)
    )
    actual = (
        current_bins.value_counts(sort=False) / len(current)
    )

    # Small epsilon prevents division by zero and log(0).
    epsilon = 1e-6
    expected = expected.clip(lower=epsilon)
    actual = actual.clip(lower=epsilon)

    # PSI formula.
    psi = ((actual - expected) * np.log(actual / expected)).sum()

    return float(psi)
