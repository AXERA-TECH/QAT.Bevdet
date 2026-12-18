"""Strict legacy BEVDet checkpoint loading and compatibility reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
from torch import Tensor, nn


def load_float_checkpoint(model: nn.Module, filename: str) -> Dict[str, int]:
    """Load a trusted local BEVDet checkpoint with exact key/shape checks."""
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint does not exist: {path}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state_dict = checkpoint.get('state_dict', checkpoint)
    state_dict = {
        (key[7:] if key.startswith('module.') else key): value
        for key, value in state_dict.items()
    }
    model_state = model.state_dict()
    missing = sorted(set(model_state) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(model_state))
    mismatched = sorted(
        key for key in set(model_state) & set(state_dict)
        if model_state[key].shape != state_dict[key].shape)
    if missing or unexpected or mismatched:
        details = [
            f'Checkpoint is not exactly compatible with {type(model).__name__}:',
            f'  missing keys: {len(missing)}',
            f'  unexpected keys: {len(unexpected)}',
            f'  shape mismatches: {len(mismatched)}',
        ]
        for title, values in (('missing', missing),
                              ('unexpected', unexpected),
                              ('mismatched', mismatched)):
            if values:
                details.append(f'  first {title}: {values[:10]}')
        raise RuntimeError('\n'.join(details))
    tensors: Dict[str, Tensor] = dict(state_dict)
    model.load_state_dict(tensors, strict=True)
    parameter_count = sum(value.numel() for value in tensors.values())
    return dict(keys=len(tensors), tensor_values=parameter_count)
