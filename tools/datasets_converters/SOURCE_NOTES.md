# Source notes

These rewritten converters were prepared for direct use in ReCA-SAM3 without
installing MMSegmentation.

## Official MMSegmentation source scripts referenced

- LoveDA:
  https://github.com/open-mmlab/mmsegmentation/blob/main/tools/dataset_converters/loveda.py
- Potsdam:
  https://github.com/open-mmlab/mmsegmentation/blob/main/tools/dataset_converters/potsdam.py
- Vaihingen:
  https://github.com/open-mmlab/mmsegmentation/blob/main/tools/dataset_converters/vaihingen.py
- iSAID:
  https://github.com/open-mmlab/mmsegmentation/blob/main/tools/dataset_converters/isaid.py

## OpenEarthMap validation without xBD

Sources retained from the dataset preparation notes:

- Official archive and validation list:
  https://zenodo.org/records/7223446
- Upstream validation selection:
  https://github.com/likyoo/SegEarth-OV/blob/main/tools/dataset_converters/openearthmap.py
- Upstream preparation protocols:
  https://github.com/likyoo/SegEarth-OV/blob/main/dataset_prepare.md
  https://github.com/YanghuiSong/ROSE-SAM3/blob/main/data_prepare.md

`openearthmap.py` reads a complete official ZIP or an extracted raw directory
containing one `val.txt`. It selects the available validation image/label pairs
without requiring xBD and expects 384 pairs by default. It does not generate a
training split, crop images, resample labels, or substitute labels for missing
RGB images. A different `--expected-count` requires an explicit data-version
decision rather than silently accepting incomplete input.

```bash
python tools/datasets_converters/openearthmap.py \
  data/datasets/OpenEarthMap/raw -o data/datasets/OpenEarthMap
```

Prepared files are written to `img_dir/val`, `ann_dir/val`, `splits/val.txt`, and
`processing_metadata.json`. The converter validates all selected pairs before
writing outputs, preserves TIFF bytes and native dimensions, and checks existing
outputs before reuse. Native label IDs remain 0..8, with background at 0 and
ignore at 255; there is no zero-label reduction.

The evaluation entry is `configs/test/openearthmap.py`, with protocol
`openearthmap_wo_xbd_val384_native9_resize1008_v1`. The main metric includes all
nine classes; the additional `landcover8` group reports IDs 1..8 without changing
GT background pixels to ignore. Current prompt names and postprocessing
thresholds are defined by the dataset and evaluation configs. Batch validation
is documented in `docs/experiment_suites.md`.

