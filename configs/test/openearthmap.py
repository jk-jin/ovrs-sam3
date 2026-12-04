_base_ = [
    "./_base_/reca_sam3_eval.py",
    "../datasets/eval/openearthmap.py",
]

experiment = dict(name="test_openearthmap", kind="evaluation")
runtime = dict(work_dir="./work_dirs/test/openearthmap")
evaluation = dict(
    dataset="openearthmap",
    split="val",
    data_version="official-zenodo7223446-wo-xbd-val384-v1",
    protocol_id="openearthmap_wo_xbd_val384_native9_resize1008_v1",
    # Keep the project's inference settings; not the baselines' tuned thresholds.
    postprocess=dict(prediction_prob_threshold=0.04),
    metric_groups=[dict(name="landcover8", class_ids=list(range(1, 9)))],
)
