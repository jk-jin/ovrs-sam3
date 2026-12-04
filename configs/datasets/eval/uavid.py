_base_ = ["../../_base_/dataloader/semantic_eval.py"]

val_dataloader = dict(
    dataset=dict(
        img_dir="data/datasets/UAVid/img_dir/test",
        ann_dir="data/datasets/UAVid/ann_dir/test",
        classes=[
        'background,cluttered ground',
        'building',
        'road',
        'tree,tree canopy',
        'grass,low vegetation',
        'car,vehicle',
        'human'
        ],
        img_suffix=".png",
        seg_suffix=".png",
        ignore_index=255,
        reduce_zero_label=False,
        background_cfg=dict(
            enabled=True,
            class_id=0,
            class_name='background,cluttered ground',
        ),
    ),
)
