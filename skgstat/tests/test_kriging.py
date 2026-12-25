import importlib
import re
import unittest
import warnings

import numpy as np
from numpy.testing import assert_array_almost_equal
from skgstat import MetricSpace, Variogram, OrdinaryKriging


class TestKrigingWarnings(unittest.TestCase):
    def test_import_does_not_replace_global_warning_handler(self):
        kriging_module = importlib.import_module('skgstat.Kriging')
        warning_handler = warnings.showwarning

        importlib.reload(kriging_module)

        self.assertIs(warnings.showwarning, warning_handler)


class TestKrigingSumModel(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.c = rng.uniform(0, 10, (60, 2))
        self.v = np.sin(self.c[:, 0]) + rng.normal(0, .7, 60)
        self.target = np.array([[3., 4.], [5., 5.], [7., 6.]])

    def _direct(self, V, search_range):
        z, sigma = [], []
        for p in self.target:
            d = np.linalg.norm(self.c - p, axis=1)
            idx = np.argsort(d)[:40]
            idx = idx[d[idx] <= search_range]
            n = len(idx)
            pair = np.linalg.norm(self.c[idx][:, None] - self.c[idx][None], axis=2)
            a = np.ones((n + 1, n + 1))
            a[:n, :n] = V.fitted_model(pair.ravel()).reshape(n, n)
            np.fill_diagonal(a, 0)
            gamma = V.fitted_model(d[idx])
            w = np.linalg.solve(a, np.append(gamma, 1))
            z.append(w[:n] @ self.v[idx])
            sigma.append(w[:n] @ gamma + w[n])
        return np.array(z), np.array(sigma)

    def test_sum_model_matches_direct_solve(self):
        for model in ('spherical+gaussian', 'exponential+spherical'):
            for use_nugget in (False, True):
                V = Variogram(self.c, self.v, model=model, maxlag=6, use_nugget=use_nugget)
                d = V.describe()
                z, sigma = self._direct(V, max(d['effective_range_1'], d['effective_range_2']))

                ok = OrdinaryKriging(V, max_points=40)
                self.assertAlmostEqual(ok.sill + ok.nugget, V.fitted_model(np.array([1e6]))[0])
                assert_array_almost_equal(ok.transform(*self.target.T), z)
                assert_array_almost_equal(ok.sigma, sigma)

                # a gaussian component without nugget makes the matrices
                # ill-conditioned, too much for the estimate lookup table
                if use_nugget or 'gaussian' not in model:
                    estimate = OrdinaryKriging(V, max_points=40, mode='estimate', precision=10000)
                    assert_array_almost_equal(estimate.transform(*self.target.T), z, decimal=2)


class TestKrigingInstantiation(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.c = np.random.gamma(10, 4, size=(50, 2))
        np.random.seed(42)
        self.v = np.random.normal(10, 2, size=50)
        self.V = Variogram(self.c, self.v, model='gaussian', normalize=False)

    def test_coordinates_and_values(self):
        ok = OrdinaryKriging(self.V)
        assert_array_almost_equal(self.c, ok.coords.coords)

    def test_coordinates_with_duplicates(self):
        c = self.c.copy()

        # create two duplicates
        c[14] = c[42]
        c[8] = c[42]

        V = Variogram(c, self.v)
        ok = OrdinaryKriging(V)

        # two instances should be removed
        self.assertEqual(len(ok.coords), 50 - 2)

    def test_min_points_type_check(self):
        with self.assertRaises(ValueError) as e:
            OrdinaryKriging(self.V, min_points=4.0)

        self.assertEqual(
            str(e.exception), 'min_points has to be an integer.'
        )

    def test_min_points_negative(self):
        with self.assertRaises(ValueError) as e:
            OrdinaryKriging(self.V, min_points=-2)

        self.assertEqual(
            str(e.exception), 'min_points can\'t be negative.'
        )

    def test_min_points_larger_max_points(self):
        with self.assertRaises(ValueError) as e:
            OrdinaryKriging(self.V, min_points=10, max_points=5)

        self.assertEqual(
            str(e.exception), 'min_points can\'t be larger than max_points.'
        )

    def test_max_points_type_check(self):
        with self.assertRaises(ValueError) as e:
            OrdinaryKriging(self.V, max_points=16.0)

        self.assertEqual(
            str(e.exception), 'max_points has to be an integer.'
        )

    def test_max_points_negative(self):
        with self.assertRaises(ValueError) as e:
            ok = OrdinaryKriging(self.V, max_points=10)
            ok.max_points = - 2

        self.assertEqual(
            str(e.exception), 'max_points can\'t be negative.'
        )

    def test_max_points_smaller_min_points(self):
        with self.assertRaises(ValueError) as e:
            ok = OrdinaryKriging(self.V, min_points=3, max_points=5)
            ok.max_points = 2

        self.assertEqual(
            str(e.exception), 'max_points can\'t be smaller than min_points.'
        )

    def test_mode_settings(self):
        # estimate mode
        ok = OrdinaryKriging(self.V, mode='estimate')
        self.assertIsNotNone(ok._prec_g)
        self.assertIsNotNone(ok._prec_dist)

        # exact mode
        ok.mode = 'exact'
        self.assertIsNone(ok._prec_g)
        self.assertIsNone(ok._prec_dist)

    def test_mode_unknown(self):
        with self.assertRaises(ValueError) as e:
            OrdinaryKriging(self.V, mode='foo')

        self.assertEqual(
            str(e.exception), "mode has to be one of 'exact', 'estimate'."
        )

    def test_precision_TypeError(self):
        with self.assertRaises(TypeError) as e:
            OrdinaryKriging(self.V, precision='5.5')

        self.assertEqual(
            str(e.exception), 'precision has to be of type int'
        )

    def test_precision_ValueError(self):
        with self.assertRaises(ValueError) as e:
            OrdinaryKriging(self.V, precision=0)

        self.assertEqual(
            str(e.exception), 'The precision has be be > 1'
        )

    def test_solver_AttributeError(self):
        with self.assertRaises(AttributeError) as e:
            OrdinaryKriging(self.V, solver='peter')

        self.assertEqual(
            str(e.exception), "solver has to be ['inv', 'numpy', 'scipy']"
        )


class TestSparseEstimatedKriging(unittest.TestCase):
    def test_sparse_estimate_matches_dense_beyond_range(self):
        coordinates = np.array([[-0.75, 0.], [0.75, 0.],
                                [0., -0.75], [0., 0.75]])
        values = np.array([1., 2., 3., 4.])
        targets = np.array([[0., 0.], [0.1, 0.1]])
        for model in ('spherical', 'cubic'):
            for precision in (100, 10000):
                variogram = Variogram(
                    coordinates, values, model=model, fit_method='manual',
                    fit_range=1., fit_sill=2.)
                dense = OrdinaryKriging(
                    variogram, min_points=4, max_points=4, mode='estimate',
                    precision=precision)
                sparse = OrdinaryKriging(
                    variogram, min_points=4, max_points=4, mode='estimate',
                    precision=precision, sparse=True)
                reference = dense.transform(*targets.T)
                with np.errstate(invalid='raise'):
                    result = sparse.transform(*targets.T)
                assert_array_almost_equal(result, reference)
                assert_array_almost_equal(sparse.sigma, dense.sigma)


class TestEstimatedNugget(unittest.TestCase):
    def test_estimate_matches_exact_beyond_range(self):
        coordinates = np.array([[-0.75, 0.], [0.75, 0.],
                                [0., -0.75], [0., 0.75]])
        values = np.array([1., 2., 3., 4.])
        targets = np.array([[0., 0.], [0.1, 0.1]])
        for model in ('spherical', 'cubic'):
            for nugget in (0., 1.):
                variogram = Variogram(
                    coordinates, values, model=model, use_nugget=True,
                    fit_method='manual', fit_range=1., fit_sill=2.,
                    fit_nugget=nugget)
                exact = OrdinaryKriging(variogram, min_points=4, max_points=4)
                estimated = OrdinaryKriging(
                    variogram, min_points=4, max_points=4, mode='estimate')
                reference = exact.transform(*targets.T)
                result = estimated.transform(*targets.T)
                assert_array_almost_equal(result, reference)
                assert_array_almost_equal(estimated.sigma, exact.sigma)


class TestPerformance(unittest.TestCase):
    """
    The TestPerformance class is not a real unittest. It will always be true.
    It does apply some benchmarking, which could be included into the testing
    framework, as soon as the OrdinaryKriging class is finalized. From that
    point on, new code should not harm the performance significantly.
    """
    def setUp(self):
        # define the target field
        def func(x, y):
            return np.sin(0.02 * np.pi * y) * np.cos(0.02 * np.pi * x)

        # create a grid
        self.grid_x, self.grid_y = np.mgrid[0:100:100j, 0:100:100j]

        # sample the field
        np.random.seed(42)
        self.x = np.random.randint(100, size=300)
        np.random.seed(1337)
        self.y = np.random.randint(100, size=300)
        self.z = func(self.x, self.y)

        # build the Variogram and Kriging class
        self.V = Variogram(list(zip(self.x, self.y)), self.z,
                           model='exponential',
                           n_lags=15,
                           maxlag=0.4,
                           normalize=False
                           )
        self.ok = OrdinaryKriging(self.V, min_points=2, max_points=5, perf=True)

    def _run_benchmark(self, points):
        xi = self.grid_x.flatten()[:points]
        yi = self.grid_y.flatten()[:points]

        # run
        res = self.ok.transform(xi, yi)
        self.ok.perf_dist *= 1000
        self.ok.perf_mat *= 1000
        self.ok.perf_solv *= 1000

        print('Benchmarking OrdinaryKriging...')
        print('-------------------------------')
        print('Points:', points)
        print('Solver:', self.ok.solver)
        print('Mode:', self.ok.mode)
        print('Build distance matrix:  %.1f ms (%.4f ms each)' %
              (np.sum(self.ok.perf_dist), np.std(self.ok.perf_dist)))
        print('Build variogram matrix: %.1f ms (%.4f ms each)' %
              (np.sum(self.ok.perf_mat), np.std(self.ok.perf_mat)))
        print('Solve kriging matrix:   %.1f ms (%.4f ms each)' %
              (np.sum(self.ok.perf_solv), np.std(self.ok.perf_solv)))
        print('---------------------------------------------')

    def test_200points_exact(self):
        self.ok.mode = 'exact'
        self.ok.solver = 'inv'
        self._run_benchmark(points=200)

    def test_2000points_exact(self):
        self.ok.mode = 'exact'
        self.ok.solver = 'inv'
        self._run_benchmark(points=2000)

    def test_200points_estimate(self):
        self.ok.mode = 'estimate'
        self.ok.solver = 'inv'
        self._run_benchmark(points=200)

    def test_2000points_estimate(self):
        self.ok.mode = 'estimate'
        self.ok.solver = 'inv'
        self._run_benchmark(points=2000)


class TestKrigingMultiprocessing(unittest.TestCase):
    def test_n_jobs_matches_single_process(self):
        rng = np.random.default_rng(42)
        c = rng.uniform(0, 10, (60, 2))
        v = np.sin(c[:, 0]) + rng.normal(0, .1, 60)
        V = Variogram(c, v, maxlag=6)
        target = ([3., 5., 7.], [4., 5., 6.])

        single = OrdinaryKriging(V)
        multi = OrdinaryKriging(V, n_jobs=2)

        expected = single.transform(*target)
        self.assertTrue(np.isfinite(expected).any())
        self.assertTrue(np.isfinite(single.sigma).any())
        assert_array_almost_equal(multi.transform(*target), expected)
        assert_array_almost_equal(multi.sigma, single.sigma)

    def test_n_jobs_uses_metric_parameters(self):
        rng = np.random.default_rng(1)
        c = rng.uniform(0, 10, (60, 2))
        v = np.sin(c[:, 0]) + rng.normal(0, .1, 60)
        space = MetricSpace(c, 'minkowski', dist_metric_kwargs={'p': 3})
        V = Variogram(space, v, dist_func='minkowski', maxlag=5)
        target = rng.uniform(0, 10, (15, 2)).T

        single = OrdinaryKriging(V)
        multi = OrdinaryKriging(V, n_jobs=2)

        expected = single.transform(*target)
        self.assertTrue(np.isfinite(expected).any())
        self.assertTrue(np.isfinite(single.sigma).any())
        assert_array_almost_equal(multi.transform(*target), expected)
        assert_array_almost_equal(multi.sigma, single.sigma)

    def test_n_jobs_rejects_variogram_description(self):
        rng = np.random.default_rng(1)
        c = rng.uniform(0, 10, (60, 2))
        v = np.sin(c[:, 0])
        V = Variogram(c, v, model='spherical')
        ok = OrdinaryKriging(V.describe(), coordinates=c, values=v, n_jobs=2)

        with self.assertRaisesRegex(ValueError, 'Variogram instance.*spherical'):
            ok.transform([3.], [4.])

    def test_n_jobs_rejects_unsupported_model(self):
        rng = np.random.default_rng(1)
        c = rng.uniform(0, 10, (60, 2))
        for model in ('harmonize', 'spherical+gaussian'):
            V = Variogram(c, np.sin(c[:, 0]), model=model, maxlag=6)
            ok = OrdinaryKriging(V, n_jobs=2)

            with self.assertRaisesRegex(ValueError, re.escape(f"the model '{model}'")):
                ok.transform([3., 5.], [4., 5.])


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
