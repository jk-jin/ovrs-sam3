_base_ = ["./semantic_only.py"]

model = dict(pipeline="sam3_semantic_instance", instance_confidence_threshold=0.5)
experiment = dict(name="semantic_instance", variant_id="semantic_instance",
                  note="Original SAM 3 semantic and instance decoding with confidence filtering and MAX fusion.")
