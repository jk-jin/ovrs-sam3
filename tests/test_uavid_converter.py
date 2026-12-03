from __future__ import annotations

import contextlib
import io
import json
import runpy
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from tests._bootstrap import REPO_ROOT, load_module

converter = load_module('tools.datasets_converters.uavid')
prompts = load_module('data.class_prompts')
COLORS = [(0, 0, 0), (128, 0, 0), (128, 64, 128), (0, 128, 0),
          (128, 128, 0), (64, 0, 128), (192, 0, 192), (64, 64, 0)]


def png(image):
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


def make_zip(path, image=None, mask=None, prefix='test_gt', sequence='seq21'):
    if mask is None:
        mask = Image.fromarray(np.array([COLORS + [(1, 2, 3)]], dtype=np.uint8))
    if image is None:
        image = Image.new('RGB', mask.size, color=(3, 4, 5))
    base = '/'.join(part for part in (prefix, sequence) if part)
    with zipfile.ZipFile(path, 'w') as source:
        source.writestr(f'{base}/Images/000000.png', png(image))
        source.writestr(f'{base}/Labels/000000.png', png(mask))
        source.writestr(f'{base}/images.mp4', b'video must not be read')


class TestUAVidConverter(unittest.TestCase):
    def run_converter(self, source, output=None, *options):
        args = [str(source), '--patch_width', '10', '--patch_height', '2',
                '--workers', '2', *options]
        if output is not None:
            args += ['-o', str(output)]
        with contextlib.redirect_stdout(io.StringIO()):
            converter.main(args)

    def test_rgb_colors_merge_both_cars_and_shift_human(self):
        mask = np.array([COLORS + [(1, 2, 3)]], dtype=np.uint8)
        actual = converter.color_label_to_index(mask)
        np.testing.assert_array_equal(actual, [[0, 1, 2, 3, 4, 5, 5, 6, 255]])
        self.assertEqual(actual.dtype, np.uint8)

    def test_original_index_mask_keeps_ignore(self):
        mask = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 255, 99]], dtype=np.uint8)
        np.testing.assert_array_equal(converter.color_label_to_index(mask),
                                      [[0, 1, 2, 3, 4, 5, 5, 6, 255, 255]])

    def test_grayscale_palette_and_transparency_masks(self):
        gray = Image.fromarray(np.array([[5, 6, 7, 255]], dtype=np.uint8))
        palette = Image.fromarray(np.array([[23, 199, 255, 1]], dtype=np.uint8)).convert('P')
        entries = [0] * 768
        for index, color in [(23, COLORS[5]), (199, COLORS[6]), (255, COLORS[7])]:
            entries[index * 3:index * 3 + 3] = color
        palette.putpalette(entries)
        palette.info['transparency'] = 1
        rgba = Image.fromarray(np.array(
            [[(*COLORS[5], 255), (*COLORS[6], 255), (*COLORS[7], 255),
              (*COLORS[0], 0)]], dtype=np.uint8))
        for mask in (gray, palette, rgba):
            with self.subTest(mode=mask.mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                make_zip(root / 'test_gt.zip', mask=mask)
                self.run_converter(root)
                output = next((root / 'ann_dir/test').glob('*.png'))
                with Image.open(output) as result:
                    self.assertEqual(result.mode, 'L')
                    expected = np.full((2, 10), 255, dtype=np.uint8)
                    expected[0, :4] = [5, 5, 6, 255]
                    np.testing.assert_array_equal(np.asarray(result), expected)

    def test_zip_only_reads_paired_pngs_and_defaults_output_to_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'test_gt.zip'
            make_zip(archive)
            original = archive.read_bytes()
            # Old release ZIPs in the same directory must never be selected.
            (root / 'uavid_v1.5_official_release_image_split.zip').write_bytes(b'unused')
            read = zipfile.ZipFile.read

            def png_only(source, member, *args, **kwargs):
                name = member.filename if isinstance(member, zipfile.ZipInfo) else member
                self.assertTrue(name.endswith('.png'), name)
                return read(source, member, *args, **kwargs)

            with patch.object(zipfile.ZipFile, 'read', png_only):
                self.run_converter(root)
            images = list((root / 'img_dir/test').glob('*.png'))
            masks = list((root / 'ann_dir/test').glob('*.png'))
            self.assertEqual([p.name for p in images], [p.name for p in masks])
            with Image.open(masks[0]) as result:
                expected = np.full((2, 10), 255, dtype=np.uint8)
                expected[0, :9] = [0, 1, 2, 3, 4, 5, 5, 6, 255]
                np.testing.assert_array_equal(np.asarray(result), expected)
            self.assertEqual(archive.read_bytes(), original)
            self.assertFalse(list(root.rglob('*.mp4')))
            self.assertEqual((root / 'splits/test.txt').read_text(), images[0].stem + '\n')
            metadata = json.loads((root / 'processing_metadata.json').read_text())
            self.assertEqual(metadata['label_space'], converter.LABEL_SPACE)
            self.assertEqual(metadata['protocol_id'], converter.PROTOCOL)
            self.assertEqual(metadata['source_frames'], 1)
            self.assertEqual(metadata['source_sequences'], ['seq21'])
            self.assertFalse(metadata['extracted_videos'])
            self.assertEqual(metadata['classes'], list(converter.UAVID_CLASSES))
            self.assertEqual(metadata['raw_id_to_class_id']['6'], 5)
            self.assertEqual(metadata['raw_id_to_class_id']['7'], 6)
            self.assertEqual(metadata['counts']['test'], dict(image_patches=1, label_patches=1))

    def test_explicit_zip_raw_folder_and_wrapped_layouts(self):
        for prefix in ('test_gt', 'download/test_gt', ''):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                raw = root / 'raw'
                raw.mkdir()
                archive = raw / 'test_gt.zip'
                make_zip(archive, prefix=prefix, sequence='seq38')
                self.run_converter(archive)
                self.assertTrue((raw / 'ann_dir/test/seq38_000000_0_2_0_10.png').is_file())
                self.run_converter(root, root / 'separate')
                self.assertTrue((root / 'separate/ann_dir/test').is_dir())

    def test_edge_crops_keep_images_and_labels_aligned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rgb = np.arange(3 * 13 * 3, dtype=np.uint8).reshape(3, 13, 3)
            ids = np.arange(3 * 13, dtype=np.uint8).reshape(3, 13) % 8
            make_zip(root / 'test_gt.zip', Image.fromarray(rgb), Image.fromarray(ids))
            self.run_converter(root)
            images = sorted((root / 'img_dir/test').glob('*.png'))
            self.assertEqual(len(images), 4)
            mapped = np.array([0, 1, 2, 3, 4, 5, 5, 6], dtype=np.uint8)[ids]
            for image_path in images:
                y1, y2, x1, x2 = map(int, image_path.stem.split('_')[-4:])
                with Image.open(image_path) as image:
                    np.testing.assert_array_equal(np.asarray(image), rgb[y1:y2, x1:x2])
                with Image.open(root / 'ann_dir/test' / image_path.name) as mask:
                    np.testing.assert_array_equal(np.asarray(mask), mapped[y1:y2, x1:x2])

    def test_default_grid_retains_1020_patches_for_official_frame_sizes(self):
        for width, count in ((3840, 6), (4096, 8)):
            boxes = list(converter.iter_crop_boxes(2160, width, 1080, 1280, 0))
            self.assertEqual(len(set(boxes)), count)
            self.assertTrue(all(y2 - y1 == 1080 and x2 - x1 == 1280
                                for y1, y2, x1, x2 in boxes))
        self.assertEqual(90 * 6 + 60 * 8, 1020)

    def test_overwrite_rebuilds_test_only_and_preserves_other_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'test_gt.zip'
            make_zip(archive)
            self.run_converter(root)
            stale = root / 'ann_dir/test/stale.png'
            stale.write_bytes(b'stale')
            preserved = ['img_dir/val/old.png', 'ann_dir/val/old.png',
                         'splits/val.txt', 'notes.txt', 'raw/keep.txt']
            for name in preserved:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'keep')
            with self.assertRaises(FileExistsError):
                self.run_converter(root)
            self.assertTrue(stale.exists())
            self.run_converter(archive, root, '--overwrite')
            self.assertFalse(stale.exists())
            for name in preserved:
                self.assertEqual((root / name).read_bytes(), b'keep')

    def test_invalid_archives_preserve_existing_outputs(self):
        for failure in ('missing_label', 'duplicate', 'bad_sequence', 'bad_size', 'corrupt'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                archive = root / 'test_gt.zip'
                make_zip(archive)
                self.run_converter(root)
                before = {p.relative_to(root): p.read_bytes()
                          for p in root.rglob('*') if p.is_file() and p != archive}
                with zipfile.ZipFile(archive, 'w') as source:
                    sequence = 'seq1' if failure == 'bad_sequence' else 'seq21'
                    image = png(Image.new('RGB', (2, 2)))
                    source.writestr(f'test_gt/{sequence}/Images/000000.png', image)
                    if failure != 'missing_label':
                        size = (1, 1) if failure == 'bad_size' else (2, 2)
                        mask = b'broken PNG' if failure == 'corrupt' else png(Image.new('L', size))
                        source.writestr(f'test_gt/{sequence}/Labels/000000.png', mask)
                    if failure == 'duplicate':
                        source.writestr('duplicate/seq21/Images/000000.png', image)
                with self.assertRaises((ValueError, OSError)):
                    self.run_converter(root, root, '--overwrite')
                after = {p.relative_to(root): p.read_bytes()
                         for p in root.rglob('*') if p.is_file() and p != archive}
                self.assertEqual(before, after)

    def test_source_zip_inside_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'img_dir/test/test_gt.zip'
            archive.parent.mkdir(parents=True)
            make_zip(archive)
            with self.assertRaisesRegex(ValueError, 'contain the source ZIP'):
                self.run_converter(archive, root, '--overwrite')
            self.assertTrue(archive.exists())

    def test_missing_archive_and_invalid_options(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                self.run_converter(Path(directory), Path(directory), '--overwrite')
        for options in (['--workers', '0'], ['--patch_width', '0'],
                        ['--overlap_area', '-1'], ['--overlap_area', '1080']):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    converter.parse_args(['test_gt.zip', *options])

    def test_config_uses_labeled_test_split_and_merged_classes(self):
        cfg = runpy.run_path(str(REPO_ROOT / 'configs/datasets/eval/uavid.py'))
        dataset = cfg['val_dataloader']['dataset']
        self.assertTrue(dataset['img_dir'].endswith('/img_dir/test'))
        self.assertTrue(dataset['ann_dir'].endswith('/ann_dir/test'))
        self.assertEqual(dataset['classes'], list(converter.UAVID_CLASSES))
        names, mapping = prompts.expand_class_prompts(dataset['classes'])
        self.assertEqual(names, list(converter.UAVID_CLASSES))
        self.assertEqual(mapping, list(range(7)))
        entry = runpy.run_path(str(REPO_ROOT / 'configs/test/uavid.py'))
        self.assertEqual(entry['evaluation']['split'], 'test')
        self.assertEqual(entry['evaluation']['protocol_id'], converter.PROTOCOL)


if __name__ == '__main__':
    unittest.main()
