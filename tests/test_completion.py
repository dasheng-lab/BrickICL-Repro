"""Regression checks for the first-n completion metric's public contract."""
import unittest

from brickicl.demo import PREFIX, TARGET
from brickicl.eval.completion import score_completion


class CompletionMetricTest(unittest.TestCase):
    def test_complete_reference(self):
        result = score_completion(PREFIX, TARGET, TARGET)
        self.assertTrue(result['success'])
        self.assertEqual(result['pose_f1'], 1)

    def test_output_after_target_is_ignored(self):
        result = score_completion(PREFIX, TARGET, TARGET + 'invalid later action\n')
        self.assertTrue(result['success'])
        self.assertEqual(result['pose_f1'], 1)

    def test_color_only_affects_success(self):
        result = score_completion(PREFIX, TARGET, TARGET.replace('blue', 'red', 1))
        self.assertFalse(result['success'])
        self.assertEqual(result['pose_f1'], 1)

    def test_empty_completion_fails(self):
        result = score_completion(PREFIX, TARGET, '')
        self.assertFalse(result['success'])
        self.assertEqual(result['pose_f1'], 0)


if __name__ == '__main__':
    unittest.main()
