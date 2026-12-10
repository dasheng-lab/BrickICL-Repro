"""The completion stop rule must work with the installed BrickNet package alone."""
import unittest
import torch

from brickicl.eval.frozen import upstream_stop_after_newlines


class NewlineStopTest(unittest.TestCase):
    def test_prompt_newlines_do_not_count(self):
        processor = upstream_stop_after_newlines()(newline_id=2,target=2,eos_id=0,prompt_len=2)
        ids = torch.tensor([[2,2,1,2,3],[2,2,2,1,2]])
        result = processor(ids,torch.zeros(2,4))
        self.assertTrue(torch.isneginf(result[0,0]))
        self.assertTrue(torch.isfinite(result[0,1:]).all())
        self.assertEqual(result[1,0].item(),0)
        self.assertTrue(torch.isneginf(result[1,1:]).all())


if __name__ == '__main__':
    unittest.main()
