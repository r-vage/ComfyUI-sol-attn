# Experimental Diff-Aid-inspired text modulation for native MiniMax H3.
# Adapted from xmarre/ComfyUI-DiffAid-Patches (MIT); see LICENSES/DiffAid-Patches.txt.

import logging
import math
import operator
import re
from dataclasses import dataclass

import torch

log = logging.getLogger(__name__)
_SIGMA_KEY = "sol_h3_text_normalized_sigma"


@dataclass(frozen=True)
class _Config:
    strength: float
    sigma_start: float
    sigma_end: float
    sigma_ramp: float
    token_weight_mode: str
    token_tail: float
    cond_only: bool


def _block_indices(spec: str, count: int) -> tuple[int, ...]:
    try:
        indices = tuple(dict.fromkeys(int(s) - 1 for s in re.split(r"[\s,;]+", spec.strip()) if s))
    except ValueError as exc:
        raise ValueError("Text modulation block_indices must be comma-separated 1-based integers.") from exc
    if not indices or any(i < 0 or i >= count for i in indices):
        raise ValueError(f"Text modulation block_indices must be within 1..{count}.")
    return indices


def _language_ranges(segments, rows: int) -> tuple[tuple[int, int], ...]:
    # Validate every range before mutating the stream. Per-row indices describe
    # masked target video/audio; only scalar modality tags identify language.
    if segments is None:
        raise ValueError("H3 text modulation requires native mod_segments metadata.")
    ranges = []
    previous = 0
    for segment in segments:
        if not isinstance(segment, (tuple, list)) or len(segment) != 3:
            raise ValueError("Expected H3 modulation segments as (start, stop, modality).")
        start, stop, tag = segment
        start, stop = operator.index(start), operator.index(stop)
        if not previous <= start <= stop <= rows:
            raise ValueError("H3 modulation segments overlap or exceed the packed sequence.")
        previous = stop
        if torch.is_tensor(tag):
            if tag.dtype == torch.bool or tag.is_floating_point() or tag.is_complex():
                raise ValueError("H3 modulation indices must have an integer dtype.")
            if tag.ndim == 1 and tag.numel() == stop - start:
                continue
            if tag.ndim != 0:
                raise ValueError("H3 per-row modulation indices must match the segment length.")
        if isinstance(tag, bool):
            raise TypeError("H3 modality tags must be integers, not booleans.")
        tag = operator.index(tag)
        if tag < 0:
            raise ValueError("H3 modality tags must be nonnegative.")
        if tag % 3 == 1 and start < stop:
            ranges.append((start, stop))
    return tuple(ranges)


def _window_gain(sigma: float | None, config: _Config) -> float:
    if config.sigma_start <= 0.0 and config.sigma_end >= 1.0:
        return 1.0
    if sigma is None:
        raise ValueError("H3 text modulation needs the sampler's sample_sigmas for a sigma window.")
    start, end, ramp = config.sigma_start, config.sigma_end, config.sigma_ramp
    if ramp == 0.0:
        return float(start <= sigma <= end)

    def smooth(value: float) -> float:
        value = min(1.0, max(0.0, value))
        return value * value * (3.0 - 2.0 * value)

    left = 1.0 if start == 0.0 else smooth((sigma - max(0.0, start - ramp)) / min(start, ramp))
    right = 1.0 if end == 1.0 else 1.0 - smooth((sigma - end) / min(1.0 - end, ramp))
    return left * right


class _SigmaWrapper(torch.nn.Module):
    def __init__(self, previous=None):
        super().__init__()
        self.previous = previous

    def cleanup(self, **kwargs):
        cleanup = getattr(self.previous, "cleanup", None)
        if cleanup is not None:
            return cleanup(**kwargs)

    def forward(self, model_function, params):
        def call(input_x, timestep, **conditioning):
            options = dict(conditioning.get("transformer_options", {}))
            schedule = options.get("sample_sigmas")
            normalized = None
            if schedule is not None and len(schedule):
                # Python scalars are local to this model call, outside H3's
                # allocation graph. Never retain a GPU tensor or first-sigma cache.
                maximum = float(schedule.abs().max()) if torch.is_tensor(schedule) else max(abs(s) for s in schedule)
                current = float(timestep.flatten()[0]) if torch.is_tensor(timestep) else float(timestep)
                normalized = min(1.0, abs(current) / maximum) if maximum > 0.0 else 0.0
            options[_SIGMA_KEY] = normalized
            options.setdefault("cond_or_uncond", params.get("cond_or_uncond"))
            conditioning["transformer_options"] = options
            return model_function(input_x, timestep, **conditioning)

        if self.previous is not None:
            return self.previous(call, params)
        return call(params["input"], params["timestep"], **params["c"])


class _TextModulationPatch(torch.nn.Module):
    def __init__(self, config: _Config, previous=None):
        super().__init__()
        self.config = config
        self.previous = previous

    def forward(self, args, extra):
        next_block = self.previous if self.previous is not None else extra["original_block"]

        def call_next():
            return next_block(args, extra) if self.previous is not None else next_block(args)

        config = self.config
        if config.strength == 0.0:
            return call_next()
        options = args.get("transformer_options", {})
        branches = options.get("cond_or_uncond")
        if config.cond_only:
            if torch.is_tensor(branches):
                branches = branches.flatten().tolist()
            # Native H3 supports one packed sample per call. Missing or mixed
            # branch metadata cannot safely identify conditional language rows.
            if branches is None or tuple(branches) != (0,):
                return call_next()
        gain = _window_gain(options.get(_SIGMA_KEY), config)
        if gain == 0.0:
            return call_next()
        img = args["img"]
        if img.ndim != 2 or not img.is_floating_point() or img.requires_grad:
            raise ValueError("H3 text modulation requires a non-autograd floating [rows, hidden] stream.")
        ranges = _language_ranges(args.get("mod_segments"), img.shape[0])
        if not ranges:
            return call_next()
        total = sum(stop - start for start, stop in ranges)
        if config.token_weight_mode == "none" or total == 1:
            alpha = img.new_tensor(config.strength * gain)
        else:
            positions = torch.linspace(0.0, 1.0, total, device=img.device, dtype=img.dtype)
            if config.token_weight_mode == "linear":
                weights = 1.0 - (1.0 - config.token_tail) * positions
            else:
                weights = torch.exp(torch.log(img.new_tensor(max(config.token_tail, 1e-6))) * positions)
            alpha = (weights.float() * (config.strength * gain)).to(img.dtype).unsqueeze(1)
        offset = 0
        for start, stop in ranges:
            text = img[start:stop]
            coefficient = alpha if alpha.ndim == 0 else alpha[offset:offset + stop - start]
            # H3 owns and updates this residual stream in place. Keep its
            # storage alive across AIMDO block scopes, with text-sized scratch.
            # Separate multiply/add preserves the original BF16 rounding.
            text.add_(text * coefficient)
            offset += stop - start
        return call_next()


class MiniMaxH3DiffAidTextModulation:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "enabled": ("BOOLEAN", {"default": True}),
            "block_indices": ("STRING", {"default": "1,13,25,37,50", "tooltip": "1-based H3 block numbers. Experimental selection; not a validated quality preset."}),
            "strength": ("FLOAT", {"default": 0.20, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": "Scale language features by 1 + strength. Zero bypasses the patch."}),
            "sigma_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip": "Lower active sigma bound: 0 is no noise, 1 is the sampler's highest sigma."}),
            "sigma_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip": "Upper active sigma bound, relative to this run's highest sigma."}),
            "sigma_ramp": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.001, "advanced": True, "tooltip": "Smooth fade outside the active sigma window. Zero uses hard boundaries."}),
            "token_weight_mode": (["none", "linear", "exponential"], {"default": "none", "tooltip": "Optional weighting across language tokens, skipping visual and audio rows."}),
            "token_tail": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "advanced": True, "tooltip": "Last language token's relative weight when token weighting is enabled."}),
            "cond_only": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Only modulate a confirmed conditional branch. Unconditional or unknown branches bypass."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/conditioning"
    DESCRIPTION = (
        "Experimental Diff-Aid-inspired language modulation for native MiniMax H3. "
        "Updates only language rows without cloning the packed video/audio stream; "
        "compatible with AIMDO allocation recording. No trained Aid weights or "
        "established H3 quality gain. Use instead of the external H3 Diff-Aid patch."
    )

    def patch(self, model, enabled=True, block_indices="1,13,25,37,50", strength=0.2,
              sigma_start=0.0, sigma_end=1.0, sigma_ramp=0.0,
              token_weight_mode="none", token_tail=0.35, cond_only=True):
        if not enabled or strength == 0.0:
            return (model,)
        if not all(math.isfinite(v) for v in (strength, sigma_start, sigma_end, sigma_ramp, token_tail)):
            raise ValueError("Text modulation settings must be finite.")
        if not 0.0 <= sigma_start <= sigma_end <= 1.0 or sigma_ramp < 0.0:
            raise ValueError("Require 0 <= sigma_start <= sigma_end <= 1 and a nonnegative sigma_ramp.")
        if token_weight_mode not in ("none", "linear", "exponential") or not 0.0 <= token_tail <= 1.0:
            raise ValueError("Invalid text token weighting mode or tail weight.")
        diffusion = model.get_model_object("diffusion_model")
        if diffusion.__class__.__name__ != "MiniMaxH3Model" or not hasattr(diffusion, "blocks"):
            raise ValueError("Diff-Aid text modulation requires a native MiniMax H3 model.")
        indices = _block_indices(block_indices, len(diffusion.blocks))
        config = _Config(strength, sigma_start, sigma_end, sigma_ramp, token_weight_mode, token_tail, cond_only)
        patched = model.clone()
        previous = patched.model_options.get("model_function_wrapper")
        if not isinstance(previous, _SigmaWrapper):
            patched.set_model_unet_function_wrapper(_SigmaWrapper(previous))
        replacements = patched.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
        for index in indices:
            patch = _TextModulationPatch(config, replacements.get(("double_block", index)))
            patched.set_model_patch_replace(patch, "dit", "double_block", index)
        log.info("[MiniMax H3 text] experimental modulation on %d blocks (strength=%.2f)", len(indices), strength)
        return (patched,)


NODE_CLASS_MAPPINGS = {"MiniMaxH3DiffAidTextModulation": MiniMaxH3DiffAidTextModulation}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3DiffAidTextModulation": "MiniMax H3 Diff-Aid Text Modulation (Experimental)",
}
