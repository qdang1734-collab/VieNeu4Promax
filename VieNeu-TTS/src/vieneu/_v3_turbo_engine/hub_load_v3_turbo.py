from __future__ import annotations
from pathlib import Path
from typing import Optional, Union
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_model
from .configuration_v3_turbo import VieNeuV3TurboConfig
from .modeling_v3_turbo import VieNeuV3TurboForTTS

def _cuda_native_bf16_supported(device: Optional[torch.device]=None) -> bool:
    """Return True only when the CUDA device supports native hardware BF16 (SM >= 8.0).

    PyTorch 2.x's ``torch.cuda.is_bf16_supported()`` defaults to ``including_emulation=True``,
    which returns True even on Turing (T4, CC 7.5) and Pascal (CC 6.1). Checking both
    compute capability >= 8.0 and ``including_emulation=False`` avoids silent BF16 emulation
    or broken kernels on Colab T4.
    """
    if not torch.cuda.is_available():
        return False
    try:
        idx = device.index if (isinstance(device, torch.device) and device.type == 'cuda' and device.index is not None) else None
        major, _minor = torch.cuda.get_device_capability(idx)
    except Exception:
        return False
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def _apply_dtype(model: VieNeuV3TurboForTTS, device: torch.device, dtype: torch.dtype) -> VieNeuV3TurboForTTS:
    model = model.to(device=device)
    if dtype == torch.float32:
        return model.float()
    if dtype == torch.float16 and device.type == 'cuda':
        return model.to(dtype=torch.float16)
    if dtype == torch.bfloat16 and device.type == 'cuda':
        if not _cuda_native_bf16_supported(device):
            raise ValueError(
                "Requested dtype bfloat16 on a CUDA GPU without native BF16 support "
                "(compute capability < 8.0, e.g. Colab T4). Use float16 or float32 instead."
            )
        return model.to(dtype=torch.bfloat16)
    return model

def load_v3_turbo_checkpoint(path_or_repo: str, *, token: Optional[Union[str, bool]]=None, device: Optional[torch.device]=None, dtype: Optional[torch.dtype]=None, subfolder: Optional[str]=None, revision: Optional[str]=None) -> VieNeuV3TurboForTTS:
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif not isinstance(device, torch.device):
        device = torch.device(device)
    if dtype is None:
        if device.type == 'cuda':
            dtype = torch.bfloat16 if _cuda_native_bf16_supported(device) else torch.float16
        else:
            dtype = torch.float32
    local = Path(path_or_repo)
    if subfolder:
        local = local / subfolder
    if local.is_dir() and (local / 'model.safetensors').is_file():
        cfg = VieNeuV3TurboConfig.from_pretrained(str(local))
        model = VieNeuV3TurboForTTS(cfg)
        load_model(model, str(local / 'model.safetensors'), strict=False, device=str(device))
        model.tie_weights()
        model = _apply_dtype(model, device, dtype)
        if next(model.parameters()).is_meta:
            raise RuntimeError(f'Checkpoint weights still on meta after load (dir={local!r}).')
        return model
    return load_v3_turbo_from_hub(path_or_repo, token=token, device=device, dtype=dtype, subfolder=subfolder, revision=revision)

def load_v3_turbo_from_hub(repo_id: str, *, token: Optional[Union[str, bool]]=None, device: Optional[torch.device]=None, dtype: Optional[torch.dtype]=None, subfolder: Optional[str]=None, revision: Optional[str]=None) -> VieNeuV3TurboForTTS:
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif not isinstance(device, torch.device):
        device = torch.device(device)
    if dtype is None:
        if device.type == 'cuda':
            dtype = torch.bfloat16 if _cuda_native_bf16_supported(device) else torch.float16
        else:
            dtype = torch.float32
    cfg_kwargs = {'token': token, 'subfolder': subfolder or ""}
    dl_kwargs = {'token': token, 'subfolder': subfolder or None}
    if revision is not None:
        cfg_kwargs['revision'] = revision
        dl_kwargs['revision'] = revision
    cfg = VieNeuV3TurboConfig.from_pretrained(repo_id, **cfg_kwargs)
    model = VieNeuV3TurboForTTS(cfg)
    weights_path = hf_hub_download(repo_id, 'model.safetensors', **dl_kwargs)
    load_model(model, weights_path, strict=False, device=str(device))
    model.tie_weights()
    model = _apply_dtype(model, device, dtype)
    if next(model.parameters()).is_meta:
        raise RuntimeError(f'Checkpoint weights still on meta after load (repo={repo_id!r}).')
    return model
