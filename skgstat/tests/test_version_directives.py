from pathlib import Path
import unittest

from skgstat import SpatioTemporalVariogram, Variogram
from skgstat.estimators import cross_matheron


REPO_ROOT = Path(__file__).resolve().parents[2]


class TestVersionDirectives(unittest.TestCase):
    def test_cross_variogram_directives_reference_1_0_25(self):
        doc = cross_matheron.__doc__ or ''
        self.assertIn('.. versionadded:: 1.0.25', doc)
        self.assertNotIn('.. versionadded:: 1.1', doc)

        variogram_members = (
            Variogram._format_values_stack,
            Variogram._calc_diff,
            Variogram._experimental.fget,
            Variogram._Variogram__get_fit_bounds,
        )
        for member in variogram_members:
            member_doc = member.__doc__ or ''
            self.assertIn('.. versionchanged:: 1.0.25', member_doc, msg=member.__qualname__)
            self.assertNotIn('.. versionchanged:: 1.1', member_doc, msg=member.__qualname__)

    def test_spatiotemporal_variogram_directive_references_1_0_26(self):
        doc = SpatioTemporalVariogram.__doc__ or ''
        self.assertIn('.. versionadded:: 1.0.26', doc)
        self.assertNotIn('.. versionadded:: 1.1', doc)

    def test_spacetime_docs_reference_1_0_26(self):
        rst_path = REPO_ROOT / 'docs' / 'reference' / 'spacetimevariogram.rst'
        tutorial_path = REPO_ROOT / 'tutorials' / '08_spatiotemporal_variogram.py'

        if not rst_path.is_file() and not tutorial_path.is_file():
            self.skipTest('Documentation files are not present in installed package')

        if rst_path.is_file():
            rst_text = rst_path.read_text(encoding='utf-8')
            self.assertIn('.. deprecated:: 1.0.26', rst_text)
            self.assertNotIn('.. deprecated:: 1.1', rst_text)

        if tutorial_path.is_file():
            tutorial_text = tutorial_path.read_text(encoding='utf-8')
            self.assertIn('With version ``1.0.26``', tutorial_text)
            self.assertNotIn('With version ``1.1``', tutorial_text)
