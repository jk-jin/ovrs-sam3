_base_ = [
    "./_base_/reca_sam3_eval.py",
    "../datasets/eval/vdd.py",
]

experiment = dict(
    name="test_vdd",
    kind="evaluation",
)

runtime = dict(
    work_dir="./work_dirs/test/vdd",
)

evaluation = dict(
    postprocess=dict(
        prediction_prob_threshold=0.5,
    ),
    dataset="vdd",
    split="test",
    data_version="prepared-test-v2",
    protocol_id="vdd_test_resize1008_v2",
)
