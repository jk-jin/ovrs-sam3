_base_ = ["../../_base_/dataloader/semantic_eval.py"]

val_dataloader = dict(
    dataset=dict(
        img_dir="data/datasets/VDD/test/src",
        ann_dir="data/datasets/VDD/test/gt",
        classes=[
        'background',
        'facade',
        'road',
        'vegetation',
        'vehicle',
        'roof,rooftop,building top',
        'water'
        ],
        img_suffix=".JPG",
        seg_suffix=".png",
        ignore_index=255,
        reduce_zero_label=False,
        background_cfg=dict(
            enabled=True,
            class_id=0,
            class_name='background',
        ),
    ),
)
