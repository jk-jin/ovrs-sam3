_base_ = ["../main/dlrsd_loveda_full.py"]

experiment = dict(name="no_inter", variant_id="no_inter", kind="ablation",
                  note="Skip cross-class attention; retain RemoteCLIP, intra-class attention and SDF.")
runtime = dict(work_dir="./work_dirs/reca_sam3_paper/no_inter/seed_42/train")
logging = dict(wandb=dict(group="ablation", tags=["reca-sam3", "no_inter"]))
model = dict(aggregation=dict(inter_class_enabled=False))
