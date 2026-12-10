"""Check that runtime-generated completion scores can be plotted without paper data."""
import json
from pathlib import Path
import tempfile
import unittest

from brickicl.plotting import plot_scores


class CompletionPlotTest(unittest.TestCase):
    def test_scores_without_paper_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'scores.json'
            source.write_text(json.dumps({'rows':[{'id':'example','source_key':'example',
                'condition':'original','samples':[{'pose_f1':1,'success':True}]*4}]}))
            output = plot_scores(source,root/'figures')
            for suffix in ['png','pdf']:
                self.assertGreater((output/f'completion_scores.{suffix}').stat().st_size,100)

    def test_empty_scores_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)/'scores.json'
            source.write_text('{"rows":[]}')
            with self.assertRaisesRegex(ValueError,'nonempty completion scores'):
                plot_scores(source,Path(temp)/'figures')


if __name__ == '__main__':
    unittest.main()
