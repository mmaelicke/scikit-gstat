"""Check parallel kriging against serial estimates and variances."""
import numpy as np
import pytest

from skgstat import OrdinaryKriging, Variogram


@pytest.mark.parametrize('model', ['spherical', 'exponential', 'gaussian', 'cubic'])
def test_parallel_kriging(model):
    rng = np.random.default_rng(42)
    coords = rng.uniform(0, 10, (30, 2))
    values = np.sin(coords[:, 0]) + coords[:, 1]
    variogram = Variogram(coords, values, model=model)
    targets = ([3., 5., 7.], [4., 5., 6.])
    serial = OrdinaryKriging(variogram, max_points=15, n_jobs=1)
    expected = serial.transform(*targets)
    assert np.isfinite(expected).all()
    assert np.isfinite(serial.sigma).all()

    for jobs in ([2, 4] if model == 'exponential' else [2]):
        parallel = OrdinaryKriging(variogram, max_points=15, n_jobs=jobs)
        actual = parallel.transform(*targets)
        np.testing.assert_allclose(actual, expected, rtol=1e-10)
        np.testing.assert_allclose(parallel.sigma, serial.sigma, rtol=1e-10, atol=1e-12)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
