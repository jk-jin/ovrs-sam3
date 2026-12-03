_base_ = [
    "./_base_/reca_sam3_eval.py",
    "../datasets/eval/uavid.py",
]

experiment = dict(
    name="test_uavid",
    kind="evaluation",
)

runtime = dict(
    work_dir="./work_dirs/test/uavid",
)

evaluation = dict(
    postprocess=dict(
        prediction_prob_threshold=0.3,
    ),
    dataset="uavid",
    split="test",
    data_version="prepared-uavid7-test-gt-v2",
    protocol_id="uavid_7class_merged_car_test_resize1008_v2",
)
