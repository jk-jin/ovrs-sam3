"""Behavioral coverage for benchmark variants, real module removal and instance fusion."""
import copy
import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tests._bootstrap import REPO_ROOT, load_module

attention = load_module("models.aggregation_attention")
variants = load_module("models.experiment_variants")
benchmark = load_module("utils.performance_benchmark")
config = load_module("engine.config")
core_module = load_module("models.sam3_image")


class PerformanceBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_no_inter_removes_parameters_and_keeps_spatial_guidance_gradients(self):
        block = attention.AggregationAttentionBlock(
            feature_dim=4, semantic_dim=4, guidance_dim=4, num_heads=1,
            dropout=0, window_scales=[36], inter_class_enabled=False,
        )
        self.assertIsNone(block.cross_attention)
        self.assertFalse(any("cross_" in key for key in block.state_dict()))
        features = torch.randn(1, 2, 4, 36, 36, requires_grad=True)
        semantic = torch.randn_like(features, requires_grad=True)
        spatial = torch.randn_like(features, requires_grad=True)
        result = block(features, (semantic,), (spatial,))
        torch.testing.assert_close(result, features + block.window_update(features, (semantic,), (spatial,)))
        result.square().mean().backward()
        self.assertGreater(semantic.grad.abs().sum().item(), 0)
        self.assertGreater(spatial.grad.abs().sum().item(), 0)

    def test_instance_fusion_selects_all_confident_masks_and_preserves_semantics(self):
        semantic = torch.logit(torch.tensor([[[[.2, .8]]], [[[.3, .6]]]]))
        masks = torch.logit(torch.tensor([[[[.9, .1]], [[.1, .9]], [[.99, .99]]],
                                         [[[.99, .99]], [[.99, .99]], [[.99, .99]]]]))
        matching = torch.logit(torch.tensor([[[.9], [.8], [.4]], [[.9], [.8], [.7]]]))
        presence = torch.logit(torch.tensor([[.9], [.1]]))
        result = variants.semantic_instance_logits(semantic, masks, matching, presence, .5).sigmoid()
        # Both accepted masks contribute; the low confidence third mask is excluded.
        torch.testing.assert_close(result, torch.tensor([[[[.729, .8]]], [[[.3, .6]]]]))
        empty = variants.semantic_instance_logits(semantic, masks[:, :0], matching[:, :0], presence, .5)
        torch.testing.assert_close(empty.sigmoid(), semantic.sigmoid())

    def test_full_weights_load_strictly_into_only_the_requested_removed_branch(self):
        full = torch.nn.Module()
        full.core = torch.nn.Module()
        full.core.feature_aggregation = torch.nn.Module()
        full.core.feature_aggregation.blocks = torch.nn.ModuleList([
            attention.AggregationAttentionBlock(feature_dim=4, semantic_dim=4, guidance_dim=4,
                                                num_heads=1, window_scales=[36])])
        for variant in ("no_inter", "no_intra"):
            model = copy.deepcopy(full)
            block = model.core.feature_aggregation.blocks[0]
            if variant == "no_inter":
                block.cross_attention = block.cross_norm_feature = block.cross_norm_semantic = None
            else:
                block.window_update = None
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "full.pth"
                torch.save({"model": full.state_dict()}, path)
                removed = benchmark.load_variant_weights(model, path, variant, True)
                self.assertTrue(removed)
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, full.state_dict()[key])
                corrupted = dict(full.state_dict())
                corrupted.pop(next(iter(model.state_dict())))
                torch.save({"model": corrupted}, path)
                with self.assertRaises(RuntimeError):
                    benchmark.load_variant_weights(model, path, variant, True)

    def test_five_configs_keep_remoteclip_for_all_reca_variants(self):
        result = subprocess.run([
            sys.executable, "tools/benchmark_performance.py", "--checkpoint", "absent/best.pth",
            "--dataset", "loveda", "--dry-run",
        ], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        jobs = json.loads(result.stdout)["jobs"]
        self.assertEqual([j["variant"] for j in jobs], list(benchmark.VARIANTS))
        for job in jobs:
            model = job["config"]["model"]
            self.assertEqual(model["remoteclip"]["enabled"], job["variant"] in ("no_intra", "no_inter", "full"))
            if model["pipeline"] == "reca":
                self.assertEqual(model["aggregation"]["inter_class_enabled"], job["variant"] != "no_inter")
                self.assertEqual(model["aggregation"]["intra_class_enabled"], job["variant"] != "no_intra")
                self.assertTrue(model["aggregation"]["use_remoteclip_guidance"])
            self.assertEqual(job["config"]["val_dataloader"]["dataset"]["classes"],
                             jobs[0]["config"]["val_dataloader"]["dataset"]["classes"])

    def test_image_selection_is_identical_and_requires_enough_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(10):
                (Path(tmp) / f"{index}.png").touch()
            cfg = dict(img_dir=tmp, img_suffix=".png")
            self.assertEqual(benchmark.select_images(cfg, 5, 42), benchmark.select_images(cfg, 5, 42))
            self.assertNotEqual(benchmark.select_images(cfg, 5, 42), benchmark.select_images(cfg, 5, 43))
            with self.assertRaises(ValueError):
                benchmark.select_images(cfg, 11, 42)

    def test_saved_full_structure_and_cli_controls_are_restored_for_each_ablation(self):
        full, _ = config.build_effective_config(REPO_ROOT / "configs/experiments/main/dlrsd_loveda_full.py")
        full["model"]["aggregation"].update(num_blocks=3, share_window_weights_across_scales=False)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps(full))
            args = argparse.Namespace(config=None, checkpoint=str(Path(tmp) / "best.pth"),
                dataset="isaid_15_ignbg", cfg_options=None, sam3_checkpoint="weights/sam3.pt",
                prompt_chunk_size=2, precision="bf16", device="cuda:1", seed=13, dry_run=False)
            for variant in ("full", "no_intra", "no_inter"):
                cfg = benchmark.variant_config(args, variant)
                self.assertEqual(cfg["model"]["aggregation"]["num_blocks"], 3)
                self.assertFalse(cfg["model"]["aggregation"]["share_window_weights_across_scales"])
                self.assertEqual(len(cfg["val_dataloader"]["dataset"]["classes"]), 15)
                self.assertEqual(cfg["model"]["prompt_chunk_size"], 2)
                self.assertEqual(cfg["runtime"]["device"], "cuda:1")
                self.assertFalse(cfg["evaluation"]["tta"]["enabled"])
            args.cfg_options = ["model.remoteclip.enabled=False", "model.aggregation.use_remoteclip_guidance=False"]
            with self.assertRaisesRegex(ValueError, "Full"):
                benchmark.variant_config(args, "no_inter")

    def test_controller_runs_five_isolated_jobs_with_one_shared_sample_list(self):
        full, _ = config.build_effective_config(REPO_ROOT / "configs/experiments/main/dlrsd_loveda_full.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "full.pth"
            checkpoint.write_bytes(b"controller-fixture")
            (root / "config.json").write_text(json.dumps(full))
            sam3 = root / "sam3.pt"
            sam3.write_bytes(b"sam3-fixture")
            for index in range(3):
                (root / f"{index}.png").touch()
            jobs = []
            def worker(command, **kwargs):
                job = json.loads(Path(command[-1]).read_text())
                jobs.append(job)
                benchmark.write_json(job["result"], dict(num_prompts=7, weights_source=job["weights_source"],
                    efficiency=dict(time_ms=10., total_parameters_m=1., peak_memory_gb=2.)))
                return SimpleNamespace(returncode=0)
            args = ["--checkpoint", str(checkpoint), "--sam3-checkpoint", str(sam3),
                    "--num-images", "2", "--output-dir", str(root / "output"),
                    "--cfg-options", f"val_dataloader.dataset.img_dir={root}"]
            with patch.object(benchmark.subprocess, "run", side_effect=worker) as launch:
                self.assertEqual(benchmark.main(args), 0)
            self.assertEqual(launch.call_count, 5)
            self.assertEqual([job["variant"] for job in jobs], list(benchmark.VARIANTS))
            self.assertEqual(len({tuple(job["images"]) for job in jobs}), 1)
            self.assertEqual(len({job["image_list_sha256"] for job in jobs}), 1)
            self.assertEqual(len(json.loads((root / "output/summary.json").read_text())), 5)

    def test_no_inter_is_an_independent_trainable_config(self):
        full, full_hash = config.build_effective_config(REPO_ROOT / "configs/experiments/main/dlrsd_loveda_full.py")
        reduced, reduced_hash = config.build_effective_config(REPO_ROOT / "configs/experiments/ablation/no_inter.py")
        self.assertTrue(reduced["model"]["remoteclip"]["enabled"])
        self.assertFalse(reduced["experiment"]["factors"]["inter_class_enabled"])
        self.assertNotEqual(full_hash, reduced_hash)

    def test_dual_baseline_executes_decoder_masks_and_fusion_once(self):
        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.query_embed = torch.nn.Embedding(2, 4)
                self.calls = 0
            def forward(self, **kwargs):
                self.calls += 1
                return torch.zeros(1, 2, 1, 4), None, torch.full((1, 1, 1), 4.), None

        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0
            def apply_prompt_cross_attention(self, encoder_hidden_states, **kwargs):
                return encoder_hidden_states
            def forward(self, **kwargs):
                self.calls += 1
                self.assert_queries = kwargs["obj_queries"]
                return dict(semantic_seg=torch.full((1, 1, 288, 288), -4.),
                            pred_masks=torch.full((1, 2, 288, 288), 4.))

        class Scorer(torch.nn.Module):
            def forward(self, *args):
                return torch.full((1, 1, 2, 1), 4.)

        decoder, head = Decoder(), Head()
        transformer = torch.nn.Module()
        transformer.d_model = 4
        transformer.decoder = decoder
        core = core_module.Sam3Image(
            backbone=torch.nn.Identity(), transformer=transformer,
            input_geometry_encoder=torch.nn.Identity(), segmentation_head=head,
            dot_prod_scoring=Scorer(), pipeline="sam3_semantic_instance", use_remoteclip_guidance=False)
        encoder_out = dict(memory=torch.zeros(1, 1, 4), pos_embed=None, padding_mask=None,
                           level_start_index=None, spatial_shapes=None, valid_ratios=None)
        with patch.object(core, "_encode_prompt", return_value=(torch.zeros(1, 1, 4), None, {"backbone_fpn": []})), \
             patch.object(core, "_run_full_encoder", return_value=encoder_out), \
             patch.object(core, "_hidden_states_to_feature_72", return_value=torch.zeros(1)):
            result = core._encode_sam3_chunk({}, SimpleNamespace(img_ids=torch.tensor([0])), None, 1, 1)
        self.assertEqual(decoder.calls, 1)
        self.assertEqual(head.calls, 1)
        self.assertIsNotNone(head.assert_queries)
        self.assertGreater(result["baseline_logits"].sigmoid().min().item(), .9)


if __name__ == "__main__":
    unittest.main()
