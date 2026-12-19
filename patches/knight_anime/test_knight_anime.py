"""No-GPU unit tests for the vendored See-through helpers in patches/knight_anime.

Run with the seethrough env (CPU only, no model weights loaded):
    env-seethrough\\Scripts\\python.exe patches\\knight_anime\\test_knight_anime.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch import nn

from knight_anime.staged import (
    BODY_TAGS_V3,
    HEAD_TAGS_V3,
    crop_head_region,
    head_bbox_from_layer,
    merge_head_layers,
    paste_head_layers,
    plan_stages,
    run_group,
)
from knight_anime.quant import NF4_REPO_MAP, cast_non_quantized_params, resolve_quant_repo


class PlanStagesTest(unittest.TestCase):
    def test_head_detail_on(self):
        self.assertEqual(plan_stages(True), ('body', 'head'))

    def test_head_detail_off(self):
        self.assertEqual(plan_stages(False), ('body',))

    def test_tag_lists(self):
        self.assertEqual(len(BODY_TAGS_V3), 13)
        self.assertEqual(len(HEAD_TAGS_V3), 11)
        self.assertEqual(BODY_TAGS_V3[2], 'head')


class HeadCropTest(unittest.TestCase):
    def test_bbox_from_layer(self):
        layer = np.zeros((1024, 1024, 4), dtype=np.uint8)
        layer[300:350, 200:300, -1] = 255
        self.assertEqual(head_bbox_from_layer(layer, scale=2.0, pad_pos=(10, 20)),
                         (390, 580, 200, 100))

    def test_bbox_from_empty_layer(self):
        self.assertIsNone(head_bbox_from_layer(np.zeros((64, 64, 4), np.uint8), 1.0, (0, 0)))

    def test_crop_pads_small_box(self):
        img = np.zeros((100, 100, 4), np.uint8)
        _, xyxy = crop_head_region(img, (40, 40, 10, 10))
        self.assertEqual(xyxy, (38, 38, 52, 52))

    def test_crop_clamps_instead_of_wrapping(self):
        img = np.arange(100 * 100, dtype=np.int32).reshape(100, 100)
        # numpy would read img[-5:5] as an empty slice, but img[-20:-10] wraps to
        # img[80:90]; clamping must never hand back the wrong pixels.
        crop, xyxy = crop_head_region(img, (-20, 10, 10, 10))
        self.assertEqual(xyxy[0], 0)
        self.assertEqual(xyxy[2], 0)
        self.assertEqual(crop.size, 0)

    def test_crop_large_box_no_padding(self):
        img = np.zeros((100, 100, 4), np.uint8)
        _, xyxy = crop_head_region(img, (10, 10, 60, 60))
        self.assertEqual(xyxy, (10, 10, 70, 70))


class PasteHeadLayersTest(unittest.TestCase):
    def _paste(self, page_pad_pos):
        img = np.full((16, 16, 4), 7, dtype=np.uint8)
        return paste_head_layers(
            [img], ['face'],
            head_pad_size=(8, 8), head_pad_pos=(0, 0),
            page_pad_pos=page_pad_pos, scale=1.0, crop_xyxy=(4, 4, 8, 8),
            resolution=16, resize=lambda src, size: src,
        )

    def test_pastes_at_crop_position(self):
        out = self._paste((0, 0))['face']
        self.assertTrue(np.all(out[4:8, 4:8] == 7))
        self.assertTrue(np.all(out[:4] == 0))
        self.assertTrue(np.all(out[:, :4] == 0))

    def test_paste_includes_page_padding(self):
        out = self._paste((2, 0))['face']
        self.assertTrue(np.all(out[4:8, 6:10] == 7))
        self.assertTrue(np.all(out[:, :6] == 0))


class RunGroupTest(unittest.TestCase):
    class _Out:
        images = ['layer-a', 'layer-b']

    class _Pipeline:
        def __init__(self):
            self.calls = []

        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            return RunGroupTest._Out()

    def test_forwards_stage_arguments(self):
        pipe = self._Pipeline()
        fullpage = np.zeros((8, 8, 4), np.uint8)
        images = run_group(pipe, fullpage, ('x', 'y'), group_index=1, steps=7, generator=None)
        self.assertEqual(images, ['layer-a', 'layer-b'])
        call = pipe.calls[0]
        self.assertEqual(call['group_index'], 1)
        self.assertEqual(call['prompt'], ['x', 'y'])
        self.assertEqual(call['num_inference_steps'], 7)
        self.assertEqual(call['guidance_scale'], 1.0)
        self.assertEqual(call['negative_prompt'], '')
        self.assertEqual(call['strength'], 1.0)
        self.assertIs(call['fullpage'], fullpage)


class MergeHeadLayersTest(unittest.TestCase):
    def test_copies_only_existing_head_tags(self):
        with tempfile.TemporaryDirectory() as td:
            head, full = Path(td) / 'head', Path(td) / 'full'
            head.mkdir()
            full.mkdir()
            (head / 'face.png').write_bytes(b'head-face')
            (head / 'headwear.png').write_bytes(b'head-headwear')
            (full / 'face.png').write_bytes(b'full-face')
            copied = merge_head_layers(head, full)
            self.assertEqual(copied, ['headwear', 'face'])
            self.assertEqual((full / 'face.png').read_bytes(), b'head-face')
            self.assertEqual((full / 'headwear.png').read_bytes(), b'head-headwear')


class QuantTest(unittest.TestCase):
    def test_resolve_quant_repo(self):
        model = 'layerdifforg/seethroughv0.0.2_layerdiff3d'
        self.assertEqual(resolve_quant_repo(model, 'nf4'), NF4_REPO_MAP[model])
        self.assertEqual(resolve_quant_repo(model, 'none'), model)
        self.assertEqual(resolve_quant_repo('local/dir', 'nf4'), 'local/dir')

    def test_cast_leaves_int_buffers_and_quantized_modules(self):
        model = nn.Sequential(nn.Linear(4, 4), nn.Embedding(5, 4))
        model[0].register_buffer('int_buf', torch.arange(4))
        cast_non_quantized_params(model, torch.float16)
        self.assertEqual(model[0].weight.dtype, torch.float16)
        self.assertEqual(model[0].bias.dtype, torch.float16)
        self.assertEqual(model[1].weight.dtype, torch.float16)
        self.assertEqual(model[0].int_buf.dtype, torch.int64)


if __name__ == '__main__':
    unittest.main(verbosity=2)
