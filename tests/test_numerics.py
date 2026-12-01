import unittest

import torch

from wam.numerics import all_ranks_finite, clip_gradients


class NumericalUpdates(unittest.TestCase):
    def test_loss_components_checked_individually(self):
        terms = {"total": torch.ones(2), "mrstft": torch.tensor([1., float("inf")])}
        self.assertFalse(all_ranks_finite(terms, distributed=False))

    def test_fp32_norm_overflow_and_invalid_elements(self):
        model = torch.nn.Linear(2, 1, bias=False)
        model.weight.grad = torch.full_like(model.weight, 1e20)
        norm = clip_gradients(model, 1.)
        self.assertEqual(norm.dtype, torch.float64)
        self.assertTrue(norm.isfinite())
        self.assertAlmostEqual(model.weight.grad.norm().item(), 1., places=6)
        model.weight.grad.fill_(float("nan"))
        self.assertFalse(clip_gradients(model, 1.).isfinite())
