import pytest
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import multivariate_normal

from skgstat import OrdinaryKriging, Variogram
from skgstat import data
from skgstat.util import shannon_entropy
from skgstat.util.cross_validation import jacknife
from skgstat.util.uncertainty import propagate


# read the sample data
def get_sample() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(os.path.dirname(__file__), 'pan_sample.csv'))
    return df


def test_shannon_entropy():
    np.random.seed(42)

    # calculate the entropy the
    x = np.random.gamma(10, 15, size=1000)
    h = shannon_entropy(x, bins=15)

    assert np.abs(h - 2.943) < 0.001


@pytest.mark.parametrize('dim', [1, 3])
def test_cross_validate_dimensions(dim):
    rng = np.random.default_rng(1)
    c = rng.uniform(0, 10, (30, dim))
    v = np.sin(c[:, 0]) + rng.normal(0, .1, 30)
    V = Variogram(c, v, maxlag=8)

    deviations = []
    for i in range(len(v)):
        ok = OrdinaryKriging(V, coordinates=np.delete(V.coordinates, i, axis=0), values=np.delete(v, i))
        deviations.append(ok.transform(*V.coordinates[[i]].T)[0] - v[i])
    expected = np.sqrt(np.nanmean(np.square(deviations)))

    assert V.cross_validate() == pytest.approx(expected)


def test_jacknife():
    # load the data sample
    df = get_sample()

    # create a Variogram
    V = Variogram(df[['x', 'y']].values, df.z.values, model='exponential', n_lags=25)

    rmse = V.cross_validate(n=30, seed=42)

    assert rmse - 16.623 < 0.1


def test_jackknife_metrics():
    # load the data sample
    df = get_sample()

    # create a Variogram
    V = Variogram(df[['x', 'y']].values, df.z.values, model='exponential', n_lags=25)

    rmse = jacknife(V, n=50, metric='RMSE', seed=1312)
    mse = jacknife(V, n=50, metric='MSE', seed=1312)

    assert np.sqrt(mse) - rmse < 0.001

    mae = jacknife(V, n=50, metric='MAE', seed=13062018)

    assert mae - 6.092 < 0.1


def test_unknown_cross_validation():
    # load the data sample
    df = get_sample()

    # create a Variogram
    V = Variogram(df[['x', 'y']].values, df.z.values, model='exponential', n_lags=25)

    with pytest.raises(AttributeError) as e:
        V.cross_validate(method='foobar')

    assert "'foobar' is not implemented" in str(e.value)


def test_uncertainty_propagation():
    # load a pancake variogram
    c, v = data.pancake().get('sample')

    V = Variogram(c, v, n_lags=15, obs_sigma=5)

    # now there should be a 15,3 shaped conf interval
    conf = V._experimental_conf_interval
    assert conf.shape[0] == 15
    assert conf.shape[1] == 3


def test_all_propagation_options():
    # load a pancake variogram
    c, v = data.pancake().get('sample')

    V = Variogram(c, v, n_lags=15)

    # propagation - experimental
    conf = propagate(V, 'values', sigma=5, evalf='experimental', num_iter=100)
    assert conf.shape == (15, 3)

    # propagation - model
    conf = propagate(V, 'values', sigma=5, evalf='model', num_iter=100)
    assert conf.shape == (100, 3)

    # propagation - parameter
    conf = propagate(V, 'values', sigma=5, evalf='parameter', num_iter=100)
    assert conf.shape == (3, 3)

    # switch model
    V.model = 'stable'
    conf = propagate(V, 'values', sigma=5, evalf='parameter', num_iter=100)
    assert conf.shape == (4, 3)


def test_propagate_many_targets():
    # load a pancake variogram
    c, v = data.pancake().get('sample')

    V = Variogram(c, v, n_lags=12)

    # propagate many
    conf_list = propagate(V, 'values', sigma=10, evalf=['experimental', 'parameter'], num_iter=50)
    assert len(conf_list) == 2

    # unstack the list
    conf_exp, conf_par = conf_list
    assert conf_exp.shape == (12, 3)
    assert conf_par.shape == (3, 3)


def _random_variogram(n: int) -> Variogram:
    rng = np.random.default_rng(1)
    c = rng.uniform(0, 10, (n, 2))
    v = np.sin(c[:, 0]) + rng.normal(0, .1, n)
    return Variogram(c, v, model='exponential', maxlag=6)


def test_information_criteria():
    V = _random_variogram(60)
    n = len(V.values)

    # reference: multivariate normal log-likelihood with GLS mean
    A = squareform(np.exp(-3 * pdist(V.coordinates) / V.parameters[0]))
    np.fill_diagonal(A, 1)
    ones = np.ones(n)
    w = np.linalg.solve(A, ones)
    mean = w @ V.values / w.sum()
    res = V.values - mean
    var = res @ np.linalg.solve(A, res) / n
    loglike = multivariate_normal(ones * mean, var * A).logpdf(V.values)

    # range and sill are fitted, the nugget is zero: k = 2
    assert V.aic == pytest.approx(2 * 2 - 2 * loglike)
    assert V.bic == pytest.approx(2 * np.log(n) - 2 * loglike)


def test_information_criteria_large_sample():
    # det(A) underflows to zero for this sample size
    V = _random_variogram(600)

    assert np.isfinite(V.aic)
    assert np.isfinite(V.bic)


@pytest.mark.parametrize('model_name', ['spherical+gaussian', 'matern+stable'])
def test_information_criteria_sum_models_unsupported(model_name):
    rng = np.random.default_rng(1)
    c = rng.uniform(0, 10, (60, 2))
    v = np.sin(c[:, 0]) + rng.normal(0, .1, 60)
    V = Variogram(c, v, model=model_name, maxlag=6)

    with pytest.raises(ValueError, match=r'do not support sum models') as exc_aic:
        _ = V.aic
    assert model_name in str(exc_aic.value)

    with pytest.raises(ValueError, match=r'do not support sum models') as exc_bic:
        _ = V.bic
    assert model_name in str(exc_bic.value)
