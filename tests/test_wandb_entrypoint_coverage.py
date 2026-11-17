from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

ACTIVE_ENTRYPOINTS = (
    "scripts/train_dinov3_detector_head.py",
    "scripts/train_dinov3_lora_fcos.py",
    "scripts/train_dinov3_mvr_fcos.py",
    "scripts/train_dinov3_lora_mvr_fcos.py",
    "scripts/evaluate_forestpersons_framework.py",
    "scripts/evaluate_mvr_sampling_experiment.py",
    "scripts/evaluate_dinov3_mvr_ann2snn.py",
    "scripts/smoke_dinov3_lora_fpn_fcos.py",
    "scripts/smoke_dinov3_lora_stride8_fcos.py",
    "scripts/segmentation/train_original_unet.py",
    "scripts/segmentation/evaluate_original_unet.py",
    "scripts/run_forestpersons_ir_phase8b_quality.py",
)


def test_active_training_and_evaluation_entrypoints_require_wandb() -> None:
    for relative_path in ACTIVE_ENTRYPOINTS:
        source = (ROOT / relative_path).read_text(encoding="utf-8")
        assert "add_wandb_arguments(parser)" in source, relative_path
        assert "ExperimentTracker.start(" in source, relative_path
