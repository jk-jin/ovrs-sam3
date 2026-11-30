from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from tests._bootstrap import load_module


aggregation = load_module("models.feature_aggregation")
attention = load_module("models.aggregation_attention")
core_mod = load_module("models.sam3_image")
expand_class_prompts = load_module("data.class_prompts").expand_class_prompts
OUTPUT_KEYS = load_module("models.task_modes").OUTPUT_KEYS


def make_aggregation(*, num_blocks=2, checkpoint=False, mode="all"):
    module = aggregation.RemoteCLIPGuidedAggregation(
        clip_text_encoder=None, use_remoteclip_guidance=False,
        feature_dim=4, num_heads=2, num_blocks=num_blocks, dropout=0,
        intra_class_enabled=False, use_checkpoint=checkpoint,
        cross_class_mode=mode,
    )
    # Uniform attention over allowed keys makes the expected output explicit.
    with torch.no_grad():
        for block in module.blocks:
            attention = block.cross_attention
            for parameter in attention.parameters():
                parameter.zero_()
            attention.v_proj.weight.copy_(torch.eye(4))
            attention.out_proj.weight.copy_(torch.eye(4))
    return module


class TestPromptAttention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cached_train_and_eval_paths_use_class_groups_in_every_block(self):
        # The same text in different original classes must remain visible.
        names, mapping = expand_class_prompts(["tree, forest", "car, vehicle", "tree"])
        allowed_keys = ([0, 2, 3, 4], [1, 2, 3, 4], [0, 1, 2, 4],
                        [0, 1, 3, 4], [0, 1, 2, 3, 4])
        for training, checkpoint in ((False, False), (True, False), (True, True)):
            with self.subTest(training=training, checkpoint=checkpoint):
                torch.manual_seed(42)
                core = core_mod.Sam3Image.__new__(core_mod.Sam3Image)
                torch.nn.Module.__init__(core)
                module = make_aggregation(checkpoint=checkpoint)
                core.feature_aggregation = module
                core.train(training)
                features = torch.randn(2, 5, 4, 72, 72, requires_grad=True)
                cache = {
                    OUTPUT_KEYS.prompt_conditioned_features_72: features,
                    "prompt_names": names, "remoteclip_feat_map": None,
                    "backbone_fpn": [None, None, torch.zeros(2, 256, 72, 72)],
                    "chunk_prompt_counts": [1, 2, 2],
                }
                batch = SimpleNamespace(
                    find_text_batch=names,
                    find_metadatas=[SimpleNamespace(
                        prompt_to_class_id=mapping,
                        class_names=["tree, forest", "car, vehicle", "tree"],
                    )],
                )
                actual = core.run_aggregation_lowres_from_cache(cache, batch)[
                    OUTPUT_KEYS.aggregated_features
                ]
                # Independent reference: average only the explicitly listed keys.
                expected = aggregation.resize_prompt_features(features, 36)
                for block in module.blocks:
                    normalized = aggregation.apply_layer_norm_bcdhw(
                        expected, block.cross_norm_feature,
                    )
                    expected = expected + torch.stack([
                        normalized[:, keys].mean(1) for keys in allowed_keys
                    ], dim=1)
                expected = aggregation.apply_layer_norm_bcdhw(
                    expected, module.feature_output_norm,
                )
                torch.testing.assert_close(actual, expected)
                expected_grad, = torch.autograd.grad(expected[:, :, 0].square().mean(), features)
                actual[:, :, 0].square().mean().backward()
                torch.testing.assert_close(features.grad, expected_grad)
                for block in module.blocks:
                    grad = block.cross_attention.v_proj.weight.grad
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum().item(), 0)

    def test_masked_alias_has_zero_direct_influence_but_other_classes_see_it(self):
        module = make_aggregation(num_blocks=1).eval()
        features = torch.randn(1, 3, 4, 72, 72, requires_grad=True)
        output = module(
            features, None, ["tree", "forest", "car"],
            sam3_fpn_72=torch.zeros(1, 256, 72, 72), prompt_to_class_id=[0, 0, 1],
        )[OUTPUT_KEYS.aggregated_features]
        grad_a, = torch.autograd.grad(output[:, 0, 0].sum(), features, retain_graph=True)
        self.assertEqual(grad_a[:, 1].abs().sum().item(), 0)
        self.assertGreater(grad_a[:, 0].abs().sum().item(), 0)
        self.assertGreater(grad_a[:, 2].abs().sum().item(), 0)
        grad_b, = torch.autograd.grad(output[:, 2, 0].sum(), features)
        for prompt in (0, 1, 2):
            self.assertGreater(grad_b[:, prompt].abs().sum().item(), 0)

    def test_single_class_and_self_only_ablation_keep_diagonal_attention(self):
        for mapping, mode in (([0], "all"), ([0, 0, 0], "all"), ([0, 0, 1], "self")):
            with self.subTest(mapping=mapping, mode=mode):
                module = make_aggregation(num_blocks=1, mode=mode).eval()
                features = torch.randn(1, len(mapping), 4, 72, 72, requires_grad=True)
                output = module(
                    features, None, ["prompt"] * len(mapping),
                    sam3_fpn_72=torch.zeros(1, 256, 72, 72), prompt_to_class_id=mapping,
                )[OUTPUT_KEYS.aggregated_features]
                resized = aggregation.resize_prompt_features(features, 36)
                block = module.blocks[0]
                expected = aggregation.apply_layer_norm_bcdhw(
                    resized + aggregation.apply_layer_norm_bcdhw(resized, block.cross_norm_feature),
                    module.feature_output_norm,
                )
                torch.testing.assert_close(output, expected)
                output[:, :, 0].square().mean().backward()
                self.assertTrue(torch.isfinite(features.grad).all())

    def test_guided_attention_blocks_alias_keys_and_values_with_nonzero_queries(self):
        torch.manual_seed(16)
        layer = attention.CrossClassAttention(
            feature_dim=4, semantic_dim=4, num_heads=2, dropout=0,
        ).eval()
        features = torch.randn(2, 3, 4, 2, 2, requires_grad=True)
        semantics = torch.randn_like(features, requires_grad=True)
        mask = torch.tensor([[True, False, True], [False, True, True], [True, True, True]])
        output = layer(features, semantics, prompt_attention_mask=mask)
        changed_features, changed_semantics = features.detach().clone(), semantics.detach().clone()
        changed_features[:, 1] += 10
        changed_semantics[:, 1] *= -20
        changed = layer(changed_features, changed_semantics, prompt_attention_mask=mask)
        torch.testing.assert_close(output[:, 0], changed[:, 0], rtol=0, atol=0)
        self.assertFalse(torch.allclose(output[:, 2], changed[:, 2]))
        feature_grad, semantic_grad = torch.autograd.grad(output[:, 0].sum(), (features, semantics))
        for grad in (feature_grad, semantic_grad):
            self.assertEqual(grad[:, 1].abs().sum().item(), 0)
            for prompt in (0, 2):
                self.assertGreater(grad[:, prompt].abs().sum().item(), 0)

    def test_distinct_classes_match_unmasked_forward_and_mapping_adds_no_state(self):
        module = make_aggregation().eval()
        features = torch.randn(1, 3, 4, 72, 72)
        fpn = torch.zeros(1, 256, 72, 72)
        state_before = {name: value.clone() for name, value in module.state_dict().items()}
        unmasked = module(features, None, ["a", "b", "c"], sam3_fpn_72=fpn)
        masked = module(features, None, ["a", "b", "c"], sam3_fpn_72=fpn,
                        prompt_to_class_id=torch.tensor([0, 1, 2]))
        torch.testing.assert_close(masked[OUTPUT_KEYS.aggregated_features],
                                   unmasked[OUTPUT_KEYS.aggregated_features], rtol=0, atol=0)
        # A mapping is per-forward data, never a parameter or persistent buffer.
        module(features, None, ["a", "b", "c"], sam3_fpn_72=fpn, prompt_to_class_id=[0, 0, 1])
        self.assertEqual(state_before.keys(), module.state_dict().keys())
        for name, value in module.state_dict().items():
            torch.testing.assert_close(value, state_before[name], rtol=0, atol=0)

    def test_mapping_must_match_the_complete_prompt_axis(self):
        module = make_aggregation()
        for mapping in ([0, 1], [[0, 0, 1]]):
            with self.subTest(mapping=mapping), self.assertRaisesRegex(ValueError, "shape \\[P\\]"):
                module(torch.zeros(1, 3, 4, 72, 72), None, ["a", "b", "c"],
                       prompt_to_class_id=mapping)


if __name__ == "__main__":
    unittest.main()
