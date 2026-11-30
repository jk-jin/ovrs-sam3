from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from tests._bootstrap import load_module, REPO_ROOT

converter = load_module('tools.datasets_converters.openearthmap')
config = load_module('engine.config')
dataset = load_module('data.dataset')


def tif(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format='TIFF')
    return stream.getvalue()


class OpenEarthMapTests(unittest.TestCase):
    def fixture(self, root, *, bad_label=False, missing_label=False):
        # The missing second RGB models an xBD entry; a training RGB must not leak in.
        (root / 'val.txt').write_text('region_1.tif\nxbd_2.tif\n')
        for sub in ['region/images', 'region/labels']:
            (root / sub).mkdir(parents=True)
        image = tif(np.full((3, 4, 3), 127, dtype=np.uint8))
        ids = np.array([[0, 1, 8, 255], [2, 3, 4, 5], [6, 7, 8, 0]], dtype=np.uint8)
        if bad_label:
            ids[0, 0] = 9
        (root / 'region/images/region_1.tif').write_bytes(image)
        (root / 'region/images/train_only.tif').write_bytes(image)
        if not missing_label:
            (root / 'region/labels/region_1.tif').write_bytes(tif(ids))
        return ids

    def test_folder_conversion_preserves_ids_and_dataset_can_read_tiff(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); raw = root / 'raw'; raw.mkdir()
            ids = self.fixture(raw); out = root / 'prepared'
            converter.main([str(raw), '-o', str(out), '--expected-count', '1'])
            self.assertEqual(list((out / 'img_dir/val').iterdir()), [out / 'img_dir/val/region_1.tif'])
            self.assertEqual((out / 'img_dir/val/region_1.tif').read_bytes(),
                             (raw / 'region/images/region_1.tif').read_bytes())
            with Image.open(out / 'ann_dir/val/region_1.tif') as mask:
                np.testing.assert_array_equal(np.array(mask), ids)
            record = json.loads((out / 'processing_metadata.json').read_text())
            self.assertEqual(record['missing_rgb'], ['xbd_2.tif'])
            ds = dataset.OVSemanticSegDataset(
                str(out / 'img_dir/val'), str(out / 'ann_dir/val'), converter.CLASSES,
                img_suffix='.tif', seg_suffix='.tif', reduce_zero_label=False,
                transforms=[dict(type='ToTensor')])
            np.testing.assert_array_equal(ds[0]['label_map'].numpy(), ids)
            # Same arguments resume idempotently.
            converter.main([str(raw), '-o', str(out), '--expected-count', '1'])

    def test_zip_and_default_count_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); raw = root / 'raw'; raw.mkdir(); self.fixture(raw)
            archive = root / 'OpenEarthMap.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                for p in raw.rglob('*'):
                    if p.is_file(): z.write(p, 'OpenEarthMap_wo_xBD/' + p.relative_to(raw).as_posix())
            out = root / 'prepared'
            with self.assertRaisesRegex(ValueError, '384'):
                converter.main([str(archive), '-o', str(out)])
            self.assertFalse(out.exists())
            converter.main([str(archive), '-o', str(out), '--expected-count', '1'])
            self.assertTrue((out / 'ann_dir/val/region_1.tif').exists())

    def test_bad_labels_and_missing_pairs_fail_before_outputs(self):
        for options in [dict(bad_label=True), dict(missing_label=True)]:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); raw = root / 'raw'; raw.mkdir(); self.fixture(raw, **options)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    converter.main([str(raw), '-o', str(root / 'out'), '--expected-count', '1'])
                self.assertFalse((root / 'out').exists())

    def test_evaluation_config_native_ids(self):
        cfg, _ = config.build_effective_config(REPO_ROOT / 'configs/test/openearthmap.py')
        ds = cfg['val_dataloader']['dataset']
        self.assertEqual(len(ds['classes']), 9)
        self.assertFalse(ds['reduce_zero_label'])
        self.assertEqual(ds['img_suffix'], '.tif')
        self.assertEqual(ds['background_cfg']['class_id'], 0)
        self.assertEqual(cfg['evaluation']['metric_groups'][0]['class_ids'], list(range(1, 9)))
        self.assertEqual(cfg['train_cfg']['max_iters'], 0)


if __name__ == '__main__':
    unittest.main()
