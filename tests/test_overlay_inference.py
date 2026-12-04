from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from tests._bootstrap import REPO_ROOT, PACKAGE_NAME, load_module

overlay = load_module("utils.overlay")
config = load_module("engine.config")
data = load_module("data.image_inference")
inference = load_module("engine.image_inference")
keys = load_module("models.task_modes").OUTPUT_KEYS


def image_size(path):
    with Image.open(path) as image:
        return image.size


def image_array(path):
    with Image.open(path) as image:
        return np.array(image)


class TestOverlayContract(unittest.TestCase):
    def test_validation_visualizer_uses_same_palette_alpha_and_original_size(self):
        visualizer = load_module("engine.visualization")
        cfg_type = load_module("config_dataclasses").VisualizerConfig
        names = [x["name"] for x in overlay.dataset_profile("loveda")[1]["classes"]]
        image = Image.new("RGB", (4,2), (100,100,100))
        with tempfile.TemporaryDirectory() as root:
            manager = visualizer.VisualizationManager(cfg_type(save_dir=root))
            manager._display_class_names = names
            labels = torch.tensor([[1,3,255,1],[1,3,255,1]])
            result = manager._overlay_label_map(image, labels, len(names))
            expected = overlay.blend(image, labels.numpy(), overlay.dataset_profile("loveda")[1])
            np.testing.assert_array_equal(np.array(result), np.array(expected))
            batch = types.SimpleNamespace(raw_images_original=[image],raw_images=[Image.new("RGB",(1008,1008))])
            self.assertEqual(manager._extract_overlay_image(batch,0).size,(4,2))

    def test_registered_class_orders_match_existing_protocols(self):
        spec = overlay.load_spec()
        self.assertEqual(set(spec["datasets"]), {"dlrsd","isaid","loveda","potsdam","vaihingen","uavid","udd5","vdd","openearthmap"})
        for name, profile in spec["datasets"].items():
            cfg, _ = config.build_effective_config(REPO_ROOT / profile["config"])
            declared = cfg["val_dataloader"]["dataset"]["classes"]
            with self.subTest(dataset=name):
                self.assertEqual(len(profile["classes"]), len(declared))
                self.assertEqual(overlay.class_mapping(name, declared), dict(enumerate(range(len(declared)))))

    def test_isaid_foreground_is_not_shifted_twice(self):
        cfg, _ = config.build_effective_config(REPO_ROOT / "configs/test/isaid_15_ignbg.py")
        mapping = overlay.class_mapping("isaid", cfg["val_dataloader"]["dataset"]["classes"])
        result = overlay.remap_labels(np.array([[0,13,14,255]]), mapping)
        self.assertEqual(result.tolist(), [[1,14,15,255]])
        spec = overlay.load_spec()["datasets"]["isaid"]["classes"]
        self.assertEqual(overlay.remap_labels(result, overlay.class_mapping("isaid", spec)).tolist(), result.tolist())

    def test_baseline_permuted_ids_and_aliases_share_exact_pixels(self):
        image = Image.new("RGB", (4,2), (100,100,100))
        with tempfile.TemporaryDirectory() as root:
            a,b = Path(root)/"a", Path(root)/"b"
            overlay.save_overlay(image, np.array([[1,3,255,1]]), "loveda",
                ["background","building","road","water","barren","forest","agricultural"], a)
            overlay.save_overlay(image, np.array([[9,2,255,9]]), "loveda",
                [{"id":2,"name":"river"},{"id":9,"name":"roof,house"}], b)
            self.assertEqual((a/"overlay.png").read_bytes(), (b/"overlay.png").read_bytes())
            shown = image_array(a/"overlay.png")
            self.assertEqual(shown[0,0].tolist(), [162,60,60])
            self.assertEqual(shown[0,2].tolist(), [100,100,100])
            self.assertEqual(image_size(a/"overlay.png"), (4,2))

    def test_invalid_or_ambiguous_classes_ids_and_alpha_fail(self):
        for names in [["road,building"],["unknown"]]:
            with self.assertRaises(ValueError): overlay.class_mapping("loveda", names)
        with self.assertRaises(ValueError): overlay.remap_labels(np.array([[8]]), {0:0})
        with self.assertRaises(ValueError): overlay.remap_labels(np.zeros((2,2,3),dtype=np.uint8), {0:0})
        for alpha in [-.1,1.1,float("nan")]:
            with self.assertRaises(ValueError): overlay.blend(Image.new("RGB", (1,1)), np.zeros((1,1),dtype=int), overlay.dataset_profile("loveda")[1], alpha)

    def test_cli_renders_baseline_without_torch_or_model_loading(self):
        # Deliberately poison torch import; baseline rendering must not need it.
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            Image.new("RGB", (5,3), (100,100,100)).save(root/"rgb.png")
            Image.fromarray(np.ones((2,2),dtype=np.uint8)).save(root/"ids.png")
            (root/"classes.json").write_text(json.dumps({"classes":[{"id":1,"name":"building"}]}))
            command = [sys.executable,"-c", "import sys,runpy; sys.modules['torch']=None; runpy.run_path('tools/visualize.py',run_name='__main__')",
                "--dataset","loveda","--input",str(root/"rgb.png"),"--prediction",str(root/"ids.png"),"--classes-json",str(root/"classes.json"),"--output-dir",str(root/"out"),"--output-size","10","6"]
            r = subprocess.run(command,cwd=REPO_ROOT,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(image_size(root/"out/overlay.png"),(10,6))
            # Repeat without --overwrite must preserve the previous result.
            r = subprocess.run(command,cwd=REPO_ROOT,capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0)


class TestImageOnlyInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_no_labels_in_batch_and_no_annotation_paths_read(self):
        cfg, _ = config.build_effective_config(REPO_ROOT/"configs/test/loveda.py")
        batch = data.build_image_batch(Image.new("RGB", (7,5)), cfg["val_dataloader"]["dataset"], "cpu")
        self.assertEqual(batch.find_targets, [])
        self.assertEqual(tuple(batch.img_batch.shape),(1,3,1008,1008))
        self.assertEqual(batch.find_metadatas[0].original_size.tolist(), [[5,7]])
        self.assertEqual(batch.raw_images_original[0].size,(7,5))
        self.assertEqual(batch.find_metadatas[0].num_classes,7)

    def test_complete_cpu_interface_with_small_mock_model_and_strict_loading(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.weight = torch.nn.Parameter(torch.tensor(0.))
            def forward(self, batch):
                assert batch.find_targets == []
                scores = torch.zeros(1,7,2,2,device=self.weight.device)
                scores[:,1] = .9
                return {keys.final_score_map:scores}
        builder = types.SimpleNamespace(build_config_from_root=lambda cfg:cfg,
                                        build_segmentor=lambda cfg:TinyModel())
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            cfg, _ = config.build_effective_config(REPO_ROOT/"configs/experiments/main/dlrsd_loveda_full.py")
            (root/"config.json").write_text(json.dumps(cfg))
            torch.save({"model":{"weight":torch.tensor(3.)}},root/"model.pth")
            fake = types.ModuleType(f"{PACKAGE_NAME}.model_builder")
            fake.ReCASAM3ModelBuilder = builder
            with patch.dict(sys.modules,{f"{PACKAGE_NAME}.model_builder":fake}):
                predictor = inference.ImageOverlayPredictor(root/"model.pth","loveda",device="cpu")
                info = predictor.predict(Image.new("RGB",(7,5)),root/"out")
                self.assertFalse(info["ground_truth_used"])
                self.assertTrue((image_array(root/"out/prediction.png")==1).all())
                self.assertEqual(image_size(root/"out/overlay.png"),(7,5))
                torch.save({"model":{"old_weight":torch.tensor(3.)}},root/"bad.pth")
                with self.assertRaises(RuntimeError):
                    inference.ImageOverlayPredictor(root/"bad.pth","loveda",device="cpu")


if __name__ == "__main__": unittest.main()
