import unittest
from unittest.mock import patch

import torch

from wam.train import evaluate, LOSS_KEYS


class ValidationMonitor(unittest.TestCase):
    def test_selected_and_full_example_means(self):
        peak = torch.tensor(0.001)
        below = torch.nextafter(peak, torch.zeros_like(peak))
        x = torch.zeros(5, 1, 6)
        x[:, 0, 0] = torch.tensor([-peak, below, 0, 0.2, 0])
        x[4, 0, 5] = 1  # Only the padded tail contains signal.
        lengths = torch.tensor([1, 2, 3, 4, 5])
        batches = [(x[:3], lengths[:3]), (x[3:], lengths[3:])]

        def losses(model, objective, batch, valid_lengths, bf16, sample):
            return {k: valid_lengths.float() * i for i, k in enumerate(LOSS_KEYS, 1)}

        with patch("wam.train.loss_terms", side_effect=losses) as forward:
            args = (torch.nn.Identity(), None, batches, torch.device("cpu"), False, False, False)
            metrics = evaluate(*args, selection_threshold_dbfs=-60.0)
            self.assertEqual(forward.call_count, len(batches))
            full = evaluate(*args)
        self.assertEqual((metrics["examples_total"], metrics["examples_selected"],
                          metrics["examples_excluded"]), (5, 2, 3))
        for i, k in enumerate(LOSS_KEYS, 1):
            self.assertEqual(metrics[k], 2.5 * i)
            self.assertEqual(metrics[f"full_{k}"], 3 * i)
            self.assertEqual(full[k], metrics[f"full_{k}"])

    def test_all_quiet_has_no_selection_score(self):
        batches = [(torch.zeros(2, 1, 8), torch.tensor([3, 8]))]
        with patch("wam.train.loss_terms", return_value={k: torch.ones(2) for k in LOSS_KEYS}):
            with self.assertRaisesRegex(ValueError, "No validation crop reached"):
                evaluate(torch.nn.Identity(), None, batches, torch.device("cpu"), False, False,
                         False, selection_threshold_dbfs=-60.0)

    def test_peak_equal_to_configured_threshold_is_included(self):
        batches = [(torch.tensor([[[-1.0]]]), torch.ones(1, dtype=torch.long))]
        with patch("wam.train.loss_terms", return_value={k: torch.ones(1) for k in LOSS_KEYS}):
            metrics = evaluate(torch.nn.Identity(), None, batches, torch.device("cpu"), False, False,
                               False, selection_threshold_dbfs=0.0)
        self.assertEqual(metrics["examples_selected"], 1)
        self.assertEqual(metrics["reconstruction"], metrics["full_reconstruction"])
