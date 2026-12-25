import unittest
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from numpy.testing import assert_array_almost_equal

from skgstat import DirectionalVariogram, Variogram, plotting


class TestDirectionalVariogramInstantiation(unittest.TestCase):
    def setUp(self):
        # set up default valures, whenever c,v are not important
        np.random.seed(1306)
        self.c = np.random.gamma(11, 2, (30, 2))
        np.random.seed(1306)
        self.v = np.random.normal(5, 4, 30)

    def test_coincident_points_do_not_warn(self):
        c = self.c.copy()
        c[1] = c[0]

        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            DV = DirectionalVariogram(c, self.v)

        # the pair of coincident points has no direction
        self.assertFalse(DV._direction_mask()[0])

    def test_standard_settings(self):
        DV = DirectionalVariogram(self.c, self.v, normalize=True)

        assert_array_almost_equal(DV.describe()["normalized_effective_range"], 436., decimal=0)
        assert_array_almost_equal(DV.describe()["normalized_sill"], 2706., decimal=0)
        assert_array_almost_equal(DV.describe()["normalized_nugget"], 0., decimal=0)

    def test_azimuth(self):
        DV = DirectionalVariogram(self.c, self.v, azimuth=-45, normalize=True)

        assert_array_almost_equal(DV.describe()["normalized_effective_range"], 23.438, decimal=3)
        assert_array_almost_equal(DV.describe()["normalized_sill"], 219.406, decimal=3)
        assert_array_almost_equal(DV.describe()["normalized_nugget"], 0., decimal=3)

    def test_invalid_azimuth(self):
        with self.assertRaises(ValueError) as e:
            DirectionalVariogram(self.c, self.v, azimuth=360)
            self.assertEqual(
                str(e),
                'The azimuth is an angle in degree and has '
                'to meet -180 <= angle <= 180'
            )

    def test_tolerance(self):
        DV = DirectionalVariogram(self.c, self.v, tolerance=15, normalize=True)

        assert_array_almost_equal(DV.describe()["normalized_effective_range"], 435.7, decimal=1)
        assert_array_almost_equal(DV.describe()["normalized_sill"], 2722.1, decimal=1)
        assert_array_almost_equal(DV.describe()["normalized_nugget"], 0., decimal=1)

    def test_invalid_tolerance(self):
        with self.assertRaises(ValueError) as e:
            DirectionalVariogram(self.c, self.v, tolerance=-1)
            self.assertEqual(
                str(e),
                'The tolerance is an angle in degree and has to '
                'meet 0 <= angle <= 360'
            )

    def test_bandwidth(self):
        DV = DirectionalVariogram(self.c, self.v, bandwidth=12, normalize=True)

        for x, y in zip([DV.describe()[name] for name in ("normalized_effective_range", "normalized_sill", "normalized_nugget")],
                        [435.733, 2715.865, 0]):
            self.assertAlmostEqual(x, y, places=3)

    def test_invalid_model(self):
        with self.assertRaises(ValueError) as e:
            DirectionalVariogram(self.c, self.v, directional_model='NotAModel')
            self.assertEqual(
                str(e),
                'NotAModel is not a valid model.'
            )

    def test_invalid_model_type(self):
        with self.assertRaises(ValueError) as e:
            DirectionalVariogram(self.c, self.v, directional_model=5)
            self.assertEqual(
                str(e),
                'The directional model has to be identified by a '
                'model name, or it has to be the search area '
                'itself'
            )

    def test_binning_change_nlags(self):
        DV = DirectionalVariogram(self.c, self.v, n_lags=5)

        self.assertEqual(DV.n_lags, 5)

        # go through the n_lags changing procedure
        DV.bin_func = 'scott'

        # with scott, there are 6 classes now
        self.assertEqual(DV.n_lags, 6)



class Mock:
    def __init__(self, c=None, v=None):
        self._X = c
        self.values = v


class TestDirectionalVariogramMethods(unittest.TestCase):
    def setUp(self):
        # set up default valures, whenever c,v are not important
        np.random.seed(11884)
        self.c = np.random.gamma(15, 3, (30, 2))
        np.random.seed(11884)
        self.v = np.random.normal(9, 2, 30)


    def test_bin_func(self):
        DV = DirectionalVariogram(self.c, self.v, n_lags=4)
        V = Variogram(self.c, self.v, n_lags=4)

        for x, y in zip (DV.bins, V.bins):
            self.assertNotEqual(x, y)

        assert_array_almost_equal(
            np.array([12.3, 24.7, 37., 49.4]), DV.bins, decimal=1
        )

    def test_directional_mask(self):
        a = np.array([[0, 0], [1, 2], [2, 1]])

        # overwrite fit method
        class Test(DirectionalVariogram):
            def fit(*args, **kwargs):
                pass

        var = Test(a, np.random.normal(0, 1, size=3))
        var._calc_direction_mask_data()

        assert_array_almost_equal(
            np.degrees(var._angles + np.pi)[:2],
            [63.4, 26.6],
            decimal=1
        )


class TestDirectionalVariogramPlotting(unittest.TestCase):
    def setUp(self):
        self._prev_backend = plotting.backend()
        plotting.backend('matplotlib')
        np.random.seed(42)
        self.c = np.random.gamma(15, 6, (40, 2))
        np.random.seed(42)
        self.v = np.random.normal(5, 1, 40)
        self.dv = DirectionalVariogram(
            self.c, self.v, azimuth=0, tolerance=45, directional_model='triangle'
        )

    def tearDown(self):
        plt.close('all')
        plotting.backend(self._prev_backend)

    def test_pair_field_default(self):
        fig = self.dv.pair_field()

        self.assertIsInstance(fig, matplotlib.figure.Figure)
        self.assertEqual(len(fig.axes), 1)
        ax = fig.axes[0]
        self.assertIsInstance(ax, matplotlib.axes.Axes)
        line_collections = [c for c in ax.collections if isinstance(c, LineCollection)]
        self.assertEqual(len(line_collections), 1)
        self.assertGreater(len(line_collections[0].get_segments()), 0)
        assert_array_almost_equal(line_collections[0].get_colors()[:, 3], 0.3)

    def test_pair_field_existing_axes(self):
        fig_in, ax = plt.subplots(1, 1)
        fig_out = self.dv.pair_field(ax=ax, cmap='viridis', points=[0, 1], alpha=0.5)

        self.assertIs(fig_out, fig_in)
        self.assertIn(ax, fig_out.axes)
        line_collections = [c for c in ax.collections if isinstance(c, LineCollection)]
        self.assertEqual(len(line_collections), 1)
        assert_array_almost_equal(line_collections[0].get_colors()[:, 3], 0.5)

    def test_pair_field_colormap_instance(self):
        cmap = matplotlib.colormaps['plasma']
        fig = self.dv.pair_field(cmap=cmap, add_points=False)

        self.assertIsInstance(fig, matplotlib.figure.Figure)
        self.assertEqual(len(fig.axes), 1)
        ax = fig.axes[0]
        self.assertEqual(len(ax.collections), 1)
        self.assertIsInstance(ax.collections[0], LineCollection)


if __name__ == '__main__':
    unittest.main()
