_base_ = ["../../_base_/dataloader/semantic_eval.py"]

# Native IDs retained, matching the upstream SegEarth/ROSE dataset definition.
# 0 is background, 1..8 are land-cover classes; 255 is ignored by our evaluator.
val_dataloader = dict(
    dataset=dict(
        img_dir="data/datasets/OpenEarthMap/img_dir/val",
        ann_dir="data/datasets/OpenEarthMap/ann_dir/val",
        classes=[
            'background', 'bareland', 'grass', 'paved surface,paved area', 'road,asphalt road',
            'tree', 'water', 'cultivated field,agricultural', 'building,roof',
        ],
        img_suffix=".tif",
        seg_suffix=".tif",
        ignore_index=255,
        reduce_zero_label=False,
        background_cfg=dict(enabled=True, class_id=0, class_name='background'),
    ),
)
