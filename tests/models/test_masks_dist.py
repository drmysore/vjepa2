# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch

from app.vjepa_2_1.models.utils.masks_dist import compute_mask_distance


class TestComputeMaskDistance(unittest.TestCase):

    def test_preserves_2d_shape_for_singleton_batch_and_token(self):
        # BS=1, N_enc=3
        masks_enc = [[torch.tensor([[0, 1, 2]], dtype=torch.int64)]]
        masks_pred = [[torch.tensor([[3, 4]], dtype=torch.int64)]]
        dists = compute_mask_distance(masks_pred, masks_enc, grid_size=16, offset_context_loss=False)
        self.assertEqual(dists[0][0].shape, (1, 3))
        # Downstream loss weighting in app/vjepa_2_1/train.py calls d_ij.unsqueeze(2)
        self.assertEqual(dists[0][0].unsqueeze(2).shape, (1, 3, 1))

        # BS=2, N_enc=1
        masks_enc_single_tok = [[torch.tensor([[0], [5]], dtype=torch.int64)]]
        masks_pred_multi = [[torch.tensor([[1, 2], [6, 7]], dtype=torch.int64)]]
        dists_single_tok = compute_mask_distance(
            masks_pred_multi, masks_enc_single_tok, grid_size=16, offset_context_loss=False
        )
        self.assertEqual(dists_single_tok[0][0].shape, (2, 1))

        # BS=1, N_enc=1
        masks_enc_both = [[torch.tensor([[0]], dtype=torch.int64)]]
        masks_pred_both = [[torch.tensor([[1]], dtype=torch.int64)]]
        dists_both = compute_mask_distance(
            masks_pred_both, masks_enc_both, grid_size=16, offset_context_loss=False
        )
        self.assertEqual(dists_both[0][0].shape, (1, 1))
        self.assertAlmostEqual(dists_both[0][0].item(), 1.0, places=6)

    def test_offset_context_loss_grid_size_below_16(self):
        # grid_size=14 corresponds to 224px / patch_size=16 (previously caused ZeroDivisionError)
        grid_size = 14
        # token 0 -> (0, 0, 0), token 2 -> (0, 0, 2): Euclidean distance = 2.0
        masks_enc = [[torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)]]
        masks_pred = [[torch.tensor([[2], [2]], dtype=torch.int64)]]
        dists = compute_mask_distance(masks_pred, masks_enc, grid_size=grid_size, offset_context_loss=True)
        expected_coeff = grid_size / 16.0
        expected = torch.tensor(
            [
                [math.sqrt(2.0 / expected_coeff), math.sqrt(1.0 / expected_coeff)],
                [math.sqrt(2.0 / expected_coeff), math.sqrt(1.0 / expected_coeff)],
            ]
        )
        self.assertEqual(dists[0][0].shape, (2, 2))
        self.assertTrue(torch.allclose(dists[0][0], expected, atol=1e-6))

    def test_offset_context_loss_non_multiple_of_16_grid_size(self):
        # grid_size=24 corresponds to 384px / patch_size=16; coeff should be 1.5, not floor-truncated to 1
        grid_size = 24
        # token 0 -> (0, 0, 0), token 24 -> (0, 1, 0), token 24*24 -> (1, 0, 0)
        # distance from (0, 0, 0) to (1, 1, 0) [id = 24*24 + 24 = 600] is sqrt(2)
        masks_enc = [[torch.tensor([[0]], dtype=torch.int64)]]
        masks_pred = [[torch.tensor([[grid_size * grid_size + grid_size]], dtype=torch.int64)]]
        dists = compute_mask_distance(masks_pred, masks_enc, grid_size=grid_size, offset_context_loss=True)
        expected = (math.sqrt(2.0) / (grid_size / 16.0)) ** 0.5
        self.assertEqual(dists[0][0].shape, (1, 1))
        self.assertAlmostEqual(dists[0][0].item(), expected, places=6)

    def test_offset_context_loss_multiples_of_16_unchanged(self):
        for grid_size in (16, 32):
            masks_enc = [[torch.tensor([[0, 1], [0, 2]], dtype=torch.int64)]]
            masks_pred = [[torch.tensor([[4], [4]], dtype=torch.int64)]]
            dists = compute_mask_distance(masks_pred, masks_enc, grid_size=grid_size, offset_context_loss=True)
            scale = 16.0 / grid_size
            expected = torch.tensor(
                [
                    [(4.0 * scale) ** 0.5, (3.0 * scale) ** 0.5],
                    [(4.0 * scale) ** 0.5, (2.0 * scale) ** 0.5],
                ]
            )
            self.assertTrue(torch.allclose(dists[0][0], expected, atol=1e-6))
