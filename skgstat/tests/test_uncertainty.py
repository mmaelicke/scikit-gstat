import numpy as np
import pytest

from skgstat import DirectionalVariogram
from skgstat.util.uncertainty import propagate


@pytest.mark.parametrize('directional_model', ['compass', 'triangle'])
def test_propagate_keeps_direction(directional_model):
    rng = np.random.default_rng(42)
    coordinates = rng.uniform(0, 100, (80, 2))
    values = np.sin(coordinates[:, 0] / 20) + rng.normal(0, 0.1, 80)
    vario = DirectionalVariogram(
        coordinates, values, azimuth=45, tolerance=20, n_lags=5,
        directional_model=directional_model
    )

    interval = propagate(vario, sigma=1e-12, num_iter=2, seed=42)

    # with negligible noise the median is the variogram itself
    np.testing.assert_allclose(interval[:, 1], vario.experimental)
