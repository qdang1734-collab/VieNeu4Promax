"""LoRA fine-tuning for VieNeu-TTS v3 Turbo.

Built on the inference classes shipped in the ``vieneu`` SDK:

* :mod:`.data`  — turns (phones, codes, speaker embedding) rows of ONE speaker into the
  2-D token sequences the model reads (no in-context reference), pads batches, and provides
  a deterministic train-only bounded weighted/balanced sampler.
* :mod:`.model` — teacher-forcing forward pass + FP32 loss for the v3 Turbo network.
* :mod:`.lora`  — attach LoRA adapters (PEFT), save / load / merge them.
* :mod:`.utils` — precision resolution (T4 FP16 / native BF16 / FP32), FP16 overflow guards,
  atomic verified checkpoints, resume compatibility validation, and Drive backup helpers.
"""
from .data import (
    BoundedWeightedSampler,
    V3TurboLoraDataset,
    build_bounded_epoch_indices,
    collate_batch,
    compute_bounded_sample_weights,
    extract_row_tags,
    load_rows,
)
from .model import compute_loss, forward_train
from .lora import attach_lora, lora_state_dict, merge_lora_into, save_adapter, load_adapter
from .utils import (
    CHECKPOINT_FORMAT_VERSION,
    PINNED_BASE_REPO,
    PINNED_BASE_REVISION,
    CheckpointError,
    ConsecutiveOverflowError,
    FP16StepGuard,
    NonFiniteGradientError,
    NonFiniteLossError,
    PrecisionSpec,
    ResumeMismatchError,
    StepOutcome,
    assert_fp32_master_weights,
    autocast_context,
    backup_checkpoint_to_drive,
    capture_rng_states,
    cuda_bf16_capabilities,
    is_cuda_native_bf16_supported,
    make_grad_scaler,
    resolve_precision,
    resolve_resume_checkpoint,
    restore_rng_states,
    safe_path,
    save_adapter_dir_atomic,
    save_checkpoint_atomic,
    validate_resume_compatibility,
    verify_checkpoint_dir,
)

__all__ = [
    "V3TurboLoraDataset", "collate_batch", "load_rows",
    "BoundedWeightedSampler", "build_bounded_epoch_indices",
    "compute_bounded_sample_weights", "extract_row_tags",
    "compute_loss", "forward_train",
    "attach_lora", "lora_state_dict", "merge_lora_into", "save_adapter", "load_adapter",
    "CHECKPOINT_FORMAT_VERSION", "PINNED_BASE_REPO", "PINNED_BASE_REVISION",
    "CheckpointError", "ConsecutiveOverflowError", "NonFiniteGradientError",
    "NonFiniteLossError", "ResumeMismatchError",
    "PrecisionSpec", "StepOutcome", "FP16StepGuard",
    "assert_fp32_master_weights", "autocast_context", "backup_checkpoint_to_drive",
    "capture_rng_states", "cuda_bf16_capabilities", "is_cuda_native_bf16_supported",
    "make_grad_scaler", "resolve_precision", "resolve_resume_checkpoint",
    "restore_rng_states", "safe_path", "save_adapter_dir_atomic",
    "save_checkpoint_atomic", "validate_resume_compatibility", "verify_checkpoint_dir",
]
