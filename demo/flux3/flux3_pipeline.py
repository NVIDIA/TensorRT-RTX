# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
FLUX 3 Image Klein text-to-image with an FP8 Torch-TensorRT-RTX transformer.

The FP8 variant of the checkpoint is loaded into a ModelOpt-quantized Diffusers transformer, which is then compiled
ahead of time in two explicit steps:

1. ``torch.export.export`` captures the transformer, with ModelOpt emitting its FP8 quantizers as TensorRT
   quantize/dequantize operations.
2. ``torch_tensorrt.dynamo.compile`` converts the exported graph into a TensorRT-RTX engine with FP8 GEMMs.

The compiled transformer is then swapped into the Diffusers FLUX 3 modular pipeline, so text encoding,
scheduling, and VAE decoding continue to run in PyTorch.
"""

import copy
import gc
import json
import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import torch

logger = logging.getLogger("rtx_demo.flux3.flux3_pipeline")

MODEL_ID = "black-forest-labs/flux-3-image-klein"
FP8_CHECKPOINT = "variants/fp8r/model.safetensors"
# Everything except the BF16 transformer weights and the NVFP4 variant; the FP8 variant replaces the transformer.
MODEL_ALLOW_PATTERNS = [
    "modular_model_index.json",
    "text_encoder/*",
    "vae/*",
    "transformer/config.json",
    "variants/fp8r/*",
]
# FLUX 3 Image Klein is step-distilled.
DEFAULT_NUM_INFERENCE_STEPS = 16
# Height and width must be multiples of the VAE scale factor (8) times the transformer patch size (2).
IMAGE_SIZE_MULTIPLE = 16
# The text window is right-padded to a multiple of this many tokens. The padding is not masked in the transformer,
# so the window size is part of the model recipe and the engine accepts any window up to a maximum length.
PROMPT_TOKEN_MULTIPLE = 80
DEFAULT_MAX_PROMPT_TOKENS = 1280
# torch_tensorrt.Input optimization length for the text window; the engine accepts every length in its range.
OPT_PROMPT_TOKENS = 400

# FLUX 3 Image Klein is trained on full scene captions. Its reference pipeline expands short requests with a 9B
# prompt upsampler, which this demo does not load, so prompts should already be full captions.
DEFAULT_PROMPT = (
    "A cinematic photograph of an astronaut in a white spacesuit with orange mission patches riding a chestnut "
    "horse across a rust-red Martian plain at golden hour. The horse is mid-gallop, kicking up fine red dust that "
    "glows in the low sunlight, and the astronaut leans forward holding the reins in one gloved hand, the gold "
    "visor reflecting the sun. Behind them, layered mesas fade into a hazy butterscotch sky with two small moons "
    "visible near the horizon. Shot on a 35mm lens at eye level, shallow depth of field, warm rim light outlining "
    "the horse and rider, fine film grain."
)

# Captions used to calibrate the static FP8 activation scales on the first run. They are representative full scene
# captions covering portraits, landscapes, products, night scenes, graphics, paintings, interiors, and macro shots.
CALIBRATION_CAPTIONS = [
    "A photorealistic close-up portrait of an elderly fisherman with a weathered, deeply lined face and a short "
    "white beard, wearing a navy wool cap and a yellow oilskin jacket beaded with rain. He stands on a wooden pier "
    "at dusk, harbor lights blurred into soft orange bokeh behind him, and looks just past the camera with pale "
    "blue eyes. Shallow depth of field, 85mm lens, cool overcast light with a warm rim light on his cheek.",
    "A wide aerial photograph of a terraced rice landscape in early morning, bright green paddies stepping down a "
    "steep hillside in curving bands, each terrace edge reflecting a thin line of sky. Low mist sits in the valley "
    "below, a small village of red-roofed houses clusters near a river, and a single dirt road winds through the "
    "frame from the lower left to the upper right.",
    "A clean product shot of a matte black wireless over-ear headphone on a seamless light gray background, angled "
    "three-quarters toward the camera. The ear cups have a subtle fabric texture and a small brushed-aluminum logo "
    'plate reading "ARC". Soft studio lighting from the upper left, a faint reflection on the glossy floor, and '
    "crisp shadows under the headband.",
    "A busy night street market in a rain-soaked city, neon signs in pink, cyan and amber reflected in puddles on "
    "the asphalt. Food stalls with steaming woks line both sides, vendors in aprons serve customers holding clear "
    "umbrellas, and hand-painted signs list prices in large characters. Cinematic composition, slight motion blur "
    "on passing pedestrians, high contrast and saturated color.",
    'A flat vector infographic poster titled "HOW SOLAR PANELS WORK" in bold navy sans-serif type at the top. '
    "Below, a simple diagram shows the sun, rays hitting a tilted blue panel on a house roof, an arrow to an "
    "inverter box, and an arrow to a battery and a light bulb. Four numbered callouts with short labels, a white "
    "background, and a limited palette of navy, sunflower yellow and teal.",
    "An oil painting in the style of nineteenth-century romantic landscape art: a stormy sea crashing against "
    "black cliffs, a lighthouse on the headland with its beam cutting through dark clouds, and a small sailing "
    "ship heeling hard in the swell. Thick impasto brushwork, dramatic chiaroscuro, a sliver of pale gold sky on "
    "the horizon.",
    "A cozy minimalist living room interior in Scandinavian style, white walls, light oak floor, a low gray linen "
    "sofa with mustard cushions, a round walnut coffee table holding a ceramic vase of dried grasses, and a large "
    "window letting in soft afternoon light across a woven wool rug. A black cat sleeps curled on an armchair in "
    "the corner. Architectural photography, straight verticals.",
    "A macro photograph of a jumping spider perched on a green leaf, its four large forward-facing eyes glossy and "
    "reflective, fine iridescent hairs on its head, front legs slightly raised. Water droplets bead on the leaf "
    "surface, the background is a smooth dark green blur, and the lighting is a diffused ring light.",
]
CALIBRATION_SIZE = 1024
CALIBRATION_SEED = 1234

# Parameter-name mappings from the Black Forest Labs checkpoint layout to Diffusers' Flux3Transformer2DModel.
_EXACT_MODULES = {
    "txt_in": "context_embedder",
    "time_in.in_layer": "timestep_embedder.linear_1",
    "time_in.out_layer": "timestep_embedder.linear_2",
    "ref_time_in.in_layer": "target_timestep_embedder.linear_1",
    "ref_time_in.out_layer": "target_timestep_embedder.linear_2",
    "final_layer.image.linear": "proj_out",
    "final_layer.image.adaLN_modulation.1": "norm_out.linear",
}
_MODULE_PREFIXES = {
    "emb_in.": "x_embedders.",
    "content_mode_blocks.": "mode_blocks.",
    "single_blocks.": "single_transformer_blocks.",
}
_BLOCK_MODULES = {
    "q_proj": "attn.to_q",
    "k_proj": "attn.to_k",
    "v_proj": "attn.to_v",
    "attn_out": "attn.to_out.0",
    "norm.query_norm": "attn.norm_q",
    "norm.key_norm": "attn.norm_k",
    "mlp_in": "ff.linear_in",
    "mlp_out": "ff.linear_out",
}
_PARAMETER_SUFFIXES = ("weight_scale", "weight", "bias", "scale")
# Training-only projection heads that the Diffusers transformer does not have.
_SKIPPED_PREFIXES = ("repa_projectors.",)


def _convert_module_name(module: str) -> str:
    if module in _EXACT_MODULES:
        return _EXACT_MODULES[module]
    for old, new in _MODULE_PREFIXES.items():
        if module.startswith(old):
            module = new + module[len(old) :]
            break
    if module.endswith(".lin"):
        return module[: -len(".lin")] + ".linear"
    for old, new in _BLOCK_MODULES.items():
        if module.endswith(f".{old}"):
            return module[: -len(old)] + new
    return module


def convert_fp8_state_dict(original: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename a Black Forest Labs FLUX 3 Image Klein checkpoint to Diffusers ``Flux3Transformer2DModel`` keys.

    Quantized linears in the FP8 variant carry a float8_e4m3fn ``weight`` and a float32 ``weight_scale`` with one
    value per output channel; activations are not pre-scaled.
    """
    state_dict: dict[str, torch.Tensor] = {}
    for key, tensor in original.items():
        if key.startswith(_SKIPPED_PREFIXES):
            continue
        suffix = next((s for s in _PARAMETER_SUFFIXES if key.endswith(f".{s}")), None)
        if suffix is None:
            raise ValueError(f"Unrecognized checkpoint tensor: {key}")
        module = key[: -(len(suffix) + 1)]
        # Norm layers store their weight as ``scale``.
        parameter = "weight" if suffix == "scale" else suffix
        if module == "final_layer.image.adaLN_modulation.1":
            # BFL stores (shift, scale); Diffusers expects (scale, shift).
            shift, scale = tensor.chunk(2, dim=0)
            tensor = torch.cat([scale, shift], dim=0)
        state_dict[f"{_convert_module_name(module)}.{parameter}"] = tensor
    return state_dict


def dequantize_fp8_state_dict(
    state_dict: dict[str, torch.Tensor], dtype: torch.dtype
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Dequantize the per-channel FP8 weights to ``dtype``.

    Returns:
        (weights, fp8_layers), where ``fp8_layers`` names the linear layers stored in FP8.
    """
    fp8_layers = sorted(key[: -len(".weight_scale")] for key in state_dict if key.endswith(".weight_scale"))
    weights = {key: value for key, value in state_dict.items() if not key.endswith(".weight_scale")}
    for name in fp8_layers:
        weight = weights[f"{name}.weight"]
        scale = state_dict[f"{name}.weight_scale"]
        if weight.dtype != torch.float8_e4m3fn or scale.shape != (weight.shape[0],):
            raise ValueError(f"Unexpected FP8 layout for {name}: {weight.dtype} {tuple(scale.shape)}")
        # Cast each layer as it is dequantized, so the whole model is never held in FP32
        weights[f"{name}.weight"] = (weight.float() * scale.float()[:, None]).to(dtype)
    return {key: value.to(dtype) for key, value in weights.items()}, fp8_layers


def configure_fp8_quantizers(
    model: torch.nn.Module, fp8_layers: list[str], input_amax: Optional[dict[str, float]]
) -> int:
    """Program ModelOpt per-tensor FP8 quantizers for the checkpoint's FP8 layers and disable all other quantizers.

    Each weight quantizer covers the layer's largest dequantized weight, re-quantizing the per-channel FP8 weights
    per tensor. Each activation quantizer uses a static calibrated range from ``input_amax``. Layers without a range,
    such as the reference-image layers that text-to-image never runs, keep FP8 weights and unquantized activations.
    With ``input_amax=None``, all activation quantizers are disabled so activation ranges can be recorded.

    Returns:
        The number of FP8 linear layers.
    """
    from modelopt.torch.quantization.nn import TensorQuantizer

    fp8_set = set(fp8_layers)
    quantized_layers = set()
    for name, module in model.named_modules():
        weight_quantizer = getattr(module, "weight_quantizer", None)
        if not isinstance(weight_quantizer, TensorQuantizer):
            continue
        if name in fp8_set:
            weight_quantizer.amax = module.weight.detach().float().abs().amax()
            if input_amax is not None and name in input_amax:
                module.input_quantizer.amax = torch.tensor(float(input_amax[name]), device=module.weight.device)
                module.input_quantizer.enable()
            else:
                module.input_quantizer.disable()
            quantized_layers.add(name)
        else:
            for attribute in ("input_quantizer", "weight_quantizer", "output_quantizer"):
                quantizer = getattr(module, attribute, None)
                if isinstance(quantizer, TensorQuantizer):
                    quantizer.disable()

    missing = sorted(fp8_set - quantized_layers)
    if missing:
        raise RuntimeError(f"Checkpoint layers without a matching ModelOpt quantizer: {missing[:5]}")
    # Any remaining quantizer without a range would otherwise need calibration data.
    for module in model.modules():
        if isinstance(module, TensorQuantizer) and module.is_enabled and module.amax is None:
            module.disable()
    return len(quantized_layers)


@contextmanager
def record_input_amax(model: torch.nn.Module, layers: list[str]):
    """Record the largest absolute input of each named linear layer while the context is active.

    Yields:
        A dictionary that maps layer names to their running maximum, filled in as the model runs.
    """
    amax: dict[str, torch.Tensor] = {}
    modules = dict(model.named_modules())

    def make_hook(name: str):
        def hook(_module, args):
            value = args[0].detach().abs().amax().float()
            amax[name] = torch.maximum(amax[name], value) if name in amax else value

        return hook

    handles = [modules[name].register_forward_pre_hook(make_hook(name)) for name in layers]
    try:
        yield amax
    finally:
        for handle in handles:
            handle.remove()


class _TensorOutputTransformer(torch.nn.Module):
    """Export wrapper that calls the transformer with ``return_dict=False`` so every graph input is a tensor."""

    def __init__(self, transformer: torch.nn.Module) -> None:
        super().__init__()
        self.transformer = transformer

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        target_timestep: torch.Tensor,
    ):
        return self.transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            target_timestep=target_timestep,
            return_dict=False,
        )


def _split_with_sizes_as_slices(tensor: torch.Tensor, split_sizes: list, dim: int = 0) -> list[torch.Tensor]:
    """Split ``tensor`` into consecutive slices; used in place of ``aten.split_with_sizes`` in the exported graph.

    Each transformer block splits its joint text-and-image sequence back into its parts. With a dynamic text length
    the split sizes are symbolic, which TensorRT converts as slices but not as ``split_with_sizes``.
    """
    outputs = []
    start = 0
    for size in split_sizes:
        outputs.append(torch.ops.aten.slice.Tensor(tensor, dim, start, start + size))
        start = start + size
    return outputs


# The transformer inputs in the order of ``_TensorOutputTransformer.forward``, and the text-length axis of the
# inputs whose length follows the prompt.
TRANSFORMER_INPUT_NAMES = [
    "hidden_states",
    "encoder_hidden_states",
    "timestep",
    "img_ids",
    "txt_ids",
    "target_timestep",
]
PROMPT_LENGTH_AXES = {"encoder_hidden_states": 1, "txt_ids": 0}


class _KeywordEngine(torch.nn.Module):
    """Give a bare ``TorchTensorRTModule``, which takes positional inputs only, the keyword call of a GraphModule.

    With ``require_full_compilation``, Torch-TensorRT can return the single engine instead of a GraphModule. The
    child keeps the ``_run_on_acc_0`` name so ``torch_tensorrt.runtime.weight_streaming`` still finds it.
    """

    def __init__(self, engine: torch.nn.Module, input_names: list[str]) -> None:
        super().__init__()
        self._run_on_acc_0 = engine
        self.input_names = input_names

    def forward(self, **kwargs: torch.Tensor):
        return self._run_on_acc_0(*(kwargs[name] for name in self.input_names))


class CompiledFlux3Transformer(torch.nn.Module):
    """Adapt a compiled FLUX 3 transformer to the Diffusers FLUX 3 modular pipeline call contract.

    The denoise step forwards only the inputs named in ``inspect.signature(transformer.forward)`` and reads
    ``transformer.dtype`` and ``transformer.config``, so the signature lists them explicitly.
    """

    def __init__(
        self,
        compiled: torch.nn.Module,
        source_transformer: torch.nn.Module,
        *,
        dtype: torch.dtype,
        device: Union[str, torch.device],
    ) -> None:
        super().__init__()
        self.compiled = compiled
        self.config = source_transformer.config
        self._dtype = dtype
        self._device = torch.device(device)

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def device(self) -> torch.device:
        return self._device

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        image_cond_hidden_states: Optional[torch.Tensor] = None,
        image_cond_ids: Optional[torch.Tensor] = None,
        target_timestep: Optional[torch.Tensor] = None,
        attention_kwargs: Optional[dict[str, Any]] = None,
        return_dict: bool = True,
    ):
        if image_cond_hidden_states is not None or image_cond_ids is not None:
            raise NotImplementedError("The compiled FLUX 3 transformer supports text-to-image only")
        if attention_kwargs:
            raise NotImplementedError("The compiled FLUX 3 transformer does not support attention overrides")
        if target_timestep is None:
            raise ValueError("The distilled FLUX 3 transformer requires target_timestep")

        # The pipeline expands timesteps to the batch with stride 0 and passes packed latents as views;
        # TensorRT-RTX requires dense, contiguous inputs.
        output = self.compiled(
            hidden_states=hidden_states.contiguous(),
            encoder_hidden_states=encoder_hidden_states.contiguous(),
            timestep=timestep.clone(memory_format=torch.contiguous_format),
            img_ids=img_ids.contiguous(),
            txt_ids=txt_ids.contiguous(),
            target_timestep=target_timestep.clone(memory_format=torch.contiguous_format),
        )
        if isinstance(output, (tuple, list)):
            output = output[0]
        if return_dict:
            from diffusers.models.modeling_outputs import Transformer2DModelOutput

            return Transformer2DModelOutput(sample=output)
        return (output,)


@dataclass(frozen=True)
class Flux3CompiledShape:
    """The image shape and longest prompt a FLUX 3 transformer engine was compiled for."""

    batch_size: int
    height: int
    width: int
    max_prompt_tokens: int


def torchtrt_compile_options(engine_cache_dir: Optional[Path], *, enable_weight_streaming: bool) -> dict[str, Any]:
    """Keyword arguments for ``torch_tensorrt.dynamo.compile``."""
    options: dict[str, Any] = {
        "pass_through_build_failures": True,
        "truncate_double": True,
        # Build a single TensorRT-RTX engine for the whole transformer instead of falling back to PyTorch.
        "require_full_compilation": True,
        # Move the PyTorch copy of the weights to host memory while the engine is built.
        "offload_module_to_cpu": True,
        # Torch-TensorRT's engine cache refits weights after a cache hit and therefore requires
        # refittable engines. Keep engines immutable unless a persistent cache is requested.
        "immutable_weights": engine_cache_dir is None,
        "enable_weight_streaming": enable_weight_streaming,
    }
    if engine_cache_dir is not None:
        engine_cache_dir.mkdir(parents=True, exist_ok=True)
        options.update(
            {
                "cache_built_engines": True,
                "reuse_cached_engines": True,
                "engine_cache_dir": str(engine_cache_dir),
                "engine_cache_size": 16 * 1024**3,
            }
        )
    return options


def prompt_length_range(max_prompt_tokens: int) -> tuple[int, int, int]:
    """(min, opt, max) text-window lengths in tokens for an engine that accepts prompts up to ``max_prompt_tokens``."""
    if max_prompt_tokens < PROMPT_TOKEN_MULTIPLE or max_prompt_tokens % PROMPT_TOKEN_MULTIPLE:
        raise ValueError(f"max_prompt_tokens must be a positive multiple of {PROMPT_TOKEN_MULTIPLE}")
    opt = min(max_prompt_tokens, OPT_PROMPT_TOKENS)
    return PROMPT_TOKEN_MULTIPLE, opt, max_prompt_tokens


def configure_weight_streaming(compiled: torch.nn.Module, budget_fraction: float) -> dict[str, int]:
    """Limit the transformer weights resident in GPU memory to a fraction of the streamable weights."""
    import torch_tensorrt

    context = torch_tensorrt.runtime.weight_streaming(compiled)
    total_budget = int(context.total_device_budget)
    if total_budget <= 0:
        raise RuntimeError("TensorRT-RTX reported no streamable weights for the compiled transformer")
    requested_budget = int(total_budget * budget_fraction)
    context.device_budget = requested_budget
    applied_budget = int(context.device_budget)
    if applied_budget != requested_budget:
        raise RuntimeError(
            f"TensorRT-RTX did not apply the requested weight budget: requested={requested_budget}, "
            f"applied={applied_budget}"
        )
    return {"total_streamable_bytes": total_budget, "device_budget_bytes": applied_budget}


def configure_runtime_cache(compiled: torch.nn.Module, runtime_cache_path: Optional[Path]) -> None:
    """Attach a TensorRT-RTX runtime cache file to every engine in ``compiled``, or detach any cache.

    The runtime cache stores the kernels TensorRT-RTX JIT-compiles for the installed GPU, so later runs can
    skip most of that work. It is loaded when the execution context is created and saved when the engine is
    released.
    """
    from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

    if runtime_cache_path is not None:
        runtime_cache_path.parent.mkdir(parents=True, exist_ok=True)
    for module in compiled.modules():
        if isinstance(module, TorchTensorRTModule):
            module.runtime_settings = module.runtime_settings.merge(
                runtime_cache=str(runtime_cache_path) if runtime_cache_path is not None else None
            )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _write_text_atomically(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so that readers see either the old file or the complete new one."""
    temporary_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temporary_path.write_text(text)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _free_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _disable_progress_bars(block) -> None:
    # set_progress_bar_config on the pipeline only reaches top-level blocks; the denoise loop is nested.
    if hasattr(block, "set_progress_bar_config"):
        block.set_progress_bar_config(disable=True)
    for child in getattr(block, "sub_blocks", {}).values():
        _disable_progress_bars(child)


class Flux3FP8TorchTensorRTPipeline:
    """FLUX 3 Image Klein text-to-image pipeline with an FP8 Torch-TensorRT-RTX compiled transformer."""

    def __init__(
        self,
        cache_dir: str = "./demo_cache",
        device: str = "cuda",
        hf_token: Optional[str] = None,
        enable_engine_cache: bool = False,
        enable_runtime_cache: bool = False,
    ):
        self.cache_dir = Path(cache_dir)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.hf_token = hf_token
        self.engine_cache_dir = self.cache_dir / "torchtrt_engines" / "flux3" / "fp8" if enable_engine_cache else None
        self.runtime_cache_path = self.cache_dir / "runtime.cache" if enable_runtime_cache else None
        self.pipe = None
        self.compiled_shape: Optional[Flux3CompiledShape] = None
        self.weight_streaming: Optional[dict[str, int]] = None
        # Seconds spent calibrating FP8 activation ranges during load(), or None when they came from the cache.
        self.calibration_seconds: Optional[float] = None

    def _check_fp8_support(self) -> None:
        if self.device.type != "cuda":
            raise RuntimeError("This demo requires a CUDA device")
        major, minor = torch.cuda.get_device_capability(self.device)
        if (major, minor) < (8, 9):
            raise RuntimeError(
                f"FP8 requires an Ada or Blackwell GPU (compute capability 8.9 or later); found {major}.{minor}"
            )

    def _download(self) -> Path:
        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                MODEL_ID, cache_dir=self.cache_dir / "hf", allow_patterns=MODEL_ALLOW_PATTERNS, token=self.hf_token
            )
        )

    def _load_fp8_transformer(self, model_path: Path) -> tuple[torch.nn.Module, list[str]]:
        import modelopt.torch.quantization as mtq
        from diffusers import Flux3Transformer2DModel
        from safetensors.torch import load_file

        weights, fp8_layers = dequantize_fp8_state_dict(
            convert_fp8_state_dict(load_file(str(model_path / FP8_CHECKPOINT))), self.dtype
        )
        # Keep the modules Diffusers runs in float32, such as the attention query and key norms, in float32.
        keep_in_fp32 = tuple(Flux3Transformer2DModel._keep_in_fp32_modules or ())
        for key, value in weights.items():
            if any(f".{module}." in f".{key}" for module in keep_in_fp32):
                weights[key] = value.float()
        config = Flux3Transformer2DModel.load_config(str(model_path), subfolder="transformer")
        with torch.device("meta"):
            transformer = Flux3Transformer2DModel.from_config(config)
        transformer.load_state_dict(weights, strict=True, assign=True)
        del weights
        transformer = transformer.to(self.device).eval()

        # Insert FP8 quantizers; their ranges are programmed from the weights and calibrated activation ranges.
        mtq.quantize(transformer, copy.deepcopy(mtq.FP8_DEFAULT_CFG), forward_loop=None)
        return transformer, fp8_layers

    def _calibration_path(self, model_path: Path) -> Path:
        # The snapshot directory is named after the checkpoint revision, so a new revision is recalibrated.
        return self.cache_dir / "calibration" / f"flux3_fp8_input_amax_{model_path.name}.json"

    def _calibrate_input_amax(self, transformer: torch.nn.Module, fp8_layers: list[str]) -> dict[str, float]:
        """Record the activation range of every FP8 layer over the calibration captions at full precision."""
        logger.info(f"Calibrating FP8 activation ranges over {len(CALIBRATION_CAPTIONS)} captions...")
        with record_input_amax(transformer, fp8_layers) as amax, torch.inference_mode():
            for index, caption in enumerate(CALIBRATION_CAPTIONS):
                self.pipe(
                    prompt=caption,
                    height=CALIBRATION_SIZE,
                    width=CALIBRATION_SIZE,
                    num_inference_steps=DEFAULT_NUM_INFERENCE_STEPS,
                    generator=torch.Generator(device=self.device).manual_seed(CALIBRATION_SEED + index),
                    output="latents",
                )
        return {name: float(value) for name, value in sorted(amax.items())}

    def load(self) -> float:
        """Download the models and load the Diffusers pipeline with the FP8 transformer. Returns the elapsed seconds.

        On the first run, the static FP8 activation ranges are calibrated and cached in the cache directory; the
        calibration time is reported separately in ``calibration_seconds``.
        """
        from diffusers import ModularPipeline

        self._check_fp8_support()
        start = time.perf_counter()
        logger.info(f"Loading {MODEL_ID} with its FP8 transformer variant...")
        model_path = self._download()
        transformer, fp8_layers = self._load_fp8_transformer(model_path)

        # Text-to-image from full captions: drop the prompt upsampler, which is a separate 9B model.
        blocks = ModularPipeline.from_pretrained(str(model_path)).blocks
        blocks.sub_blocks.pop("prompt_upsampler")
        self.pipe = blocks.init_pipeline(str(model_path))
        # The model card runs the VAE in float32.
        self.pipe.load_components(
            names=["text_encoder", "tokenizer", "vae"], dtype={"vae": torch.float32, "default": self.dtype}
        )
        self.pipe.update_components(transformer=transformer)
        self.pipe.to(self.device)
        _disable_progress_bars(self.pipe._blocks)

        calibration_path = self._calibration_path(model_path)
        self.calibration_seconds = None
        if calibration_path.is_file():
            input_amax = json.loads(calibration_path.read_text())["input_amax"]
            logger.info(f"Loaded FP8 activation ranges from {calibration_path}")
        else:
            calibration_start = time.perf_counter()
            configure_fp8_quantizers(transformer, fp8_layers, input_amax=None)
            input_amax = self._calibrate_input_amax(transformer, fp8_layers)
            calibration_path.parent.mkdir(parents=True, exist_ok=True)
            _write_text_atomically(
                calibration_path,
                json.dumps(
                    {
                        "model": MODEL_ID,
                        "revision": model_path.name,
                        "checkpoint": FP8_CHECKPOINT,
                        "captions": len(CALIBRATION_CAPTIONS),
                        "size": CALIBRATION_SIZE,
                        "steps": DEFAULT_NUM_INFERENCE_STEPS,
                        "input_amax": input_amax,
                    },
                    indent=1,
                )
                + "\n",
            )
            self.calibration_seconds = time.perf_counter() - calibration_start
            logger.info(f"Saved FP8 activation ranges to {calibration_path}")
        num_fp8_layers = configure_fp8_quantizers(transformer, fp8_layers, input_amax)
        logger.info(f"Loaded {num_fp8_layers} FP8 linear layers")
        return time.perf_counter() - start

    def _capture_transformer_inputs(
        self, batch_size: int, height: int, width: int, max_prompt_tokens: int
    ) -> dict[str, torch.Tensor]:
        """Run one denoising step and record the exact transformer inputs the pipeline produces."""
        captured: dict[str, torch.Tensor] = {}

        def capture(_module, _args, kwargs):
            if not captured:
                captured.update(
                    {
                        name: value.detach().contiguous().clone()
                        for name, value in kwargs.items()
                        if torch.is_tensor(value)
                    }
                )

        handle = self.pipe.transformer.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            # A full caption gives a text window inside the engine's length range for export.
            self.pipe(
                prompt=DEFAULT_PROMPT,
                num_images_per_prompt=batch_size,
                height=height,
                width=width,
                num_inference_steps=1,
                max_sequence_length=max_prompt_tokens,
                output="latents",
            )
        finally:
            handle.remove()
        return {name: captured[name] for name in TRANSFORMER_INPUT_NAMES}

    def compile_transformer(
        self,
        batch_size: int = 1,
        height: int = 1024,
        width: int = 1024,
        max_prompt_tokens: int = DEFAULT_MAX_PROMPT_TOKENS,
        weight_streaming_budget: Optional[float] = None,
    ) -> dict[str, float]:
        """Export and compile the transformer for one image shape, then swap it into the pipeline.

        Args:
            batch_size: Images per prompt.
            height: Image height in pixels.
            width: Image width in pixels.
            max_prompt_tokens: Longest prompt text window the engine accepts, a multiple of 80 tokens.
                Longer prompts are truncated.
            weight_streaming_budget: Optional fraction [0, 1] of the streamable transformer weights kept in GPU memory.
                Zero streams the most weights; None disables weight streaming.

        Returns:
            Timings in seconds for each compilation phase.
        """
        import torch_tensorrt
        from modelopt.torch.quantization.utils import export_torch_mode

        if self.pipe is None:
            raise RuntimeError("Call load() before compile_transformer()")
        if self.compiled_shape is not None:
            raise RuntimeError(
                "The transformer has already been compiled; create a new pipeline to compile another shape"
            )
        if height <= 0 or width <= 0 or height % IMAGE_SIZE_MULTIPLE or width % IMAGE_SIZE_MULTIPLE:
            raise ValueError(f"height and width must be positive multiples of {IMAGE_SIZE_MULTIPLE}")
        min_tokens, opt_tokens, max_tokens = prompt_length_range(max_prompt_tokens)
        if weight_streaming_budget is not None and not 0.0 <= weight_streaming_budget <= 1.0:
            raise ValueError("weight_streaming_budget must be in the range [0, 1]")

        logging.getLogger("torch_tensorrt.dynamo.conversion.converter_utils").setLevel(logging.ERROR)
        # The engine is specialized to the image shape; the text window can be any length in its range.
        sample_inputs = self._capture_transformer_inputs(batch_size, height, width, max_tokens)
        for name, value in sample_inputs.items():
            logger.debug(f"Transformer input {name}: shape={tuple(value.shape)} dtype={value.dtype}")
        # A single-window engine has a fixed text length; torch.export rejects a dimension with min == max.
        dynamic_text = max_tokens > min_tokens
        prompt_tokens = torch.export.Dim("prompt_tokens", min=min_tokens, max=max_tokens) if dynamic_text else None
        dynamic_shapes = {
            name: {PROMPT_LENGTH_AXES[name]: prompt_tokens} if dynamic_text and name in PROMPT_LENGTH_AXES else None
            for name in TRANSFORMER_INPUT_NAMES
        }
        compile_inputs = {}
        for name, value in sample_inputs.items():
            if dynamic_text and name in PROMPT_LENGTH_AXES:
                shapes = []
                for length in (min_tokens, opt_tokens, max_tokens):
                    shape = list(value.shape)
                    shape[PROMPT_LENGTH_AXES[name]] = length
                    shapes.append(shape)
                compile_inputs[name] = torch_tensorrt.Input(
                    min_shape=shapes[0], opt_shape=shapes[1], max_shape=shapes[2], dtype=value.dtype
                )
            else:
                compile_inputs[name] = torch_tensorrt.Input.from_tensor(value)
        source_transformer = self.pipe.transformer
        export_module = _TensorOutputTransformer(source_transformer)

        # Step 1: capture the transformer graph, with ModelOpt emitting TensorRT FP8 quantize operations.
        logger.info("Step 1/2: Exporting the transformer with torch.export...")
        start = time.perf_counter()
        with export_torch_mode():
            exported_program = torch.export.export(
                export_module, args=(), kwargs=sample_inputs, dynamic_shapes=dynamic_shapes, strict=False
            )
        exported_program = exported_program.run_decompositions(
            {torch.ops.aten.split_with_sizes.default: _split_with_sizes_as_slices}
        )
        export_seconds = time.perf_counter() - start

        # Step 2: build a TensorRT-RTX engine from the exported graph.
        logger.info("Step 2/2: Compiling the transformer with torch_tensorrt.dynamo.compile...")
        if self.engine_cache_dir is not None:
            logger.info(f"Torch-TensorRT engine cache: {self.engine_cache_dir}")
        start = time.perf_counter()
        compiled = torch_tensorrt.dynamo.compile(
            exported_program,
            arg_inputs=(),
            kwarg_inputs=compile_inputs,
            **torchtrt_compile_options(
                self.engine_cache_dir, enable_weight_streaming=weight_streaming_budget is not None
            ),
        )
        _synchronize(self.device)
        compile_seconds = time.perf_counter() - start
        from torch_tensorrt.dynamo.runtime import TorchTensorRTModule

        if isinstance(compiled, TorchTensorRTModule):
            compiled = _KeywordEngine(compiled, TRANSFORMER_INPUT_NAMES)

        self.pipe.update_components(
            transformer=CompiledFlux3Transformer(compiled, source_transformer, dtype=self.dtype, device=self.device)
        )
        del exported_program, export_module, source_transformer
        _free_memory(self.device)

        if self.runtime_cache_path is not None:
            logger.info(f"TensorRT-RTX runtime cache: {self.runtime_cache_path}")
        configure_runtime_cache(compiled, self.runtime_cache_path)

        if weight_streaming_budget is not None:
            self.weight_streaming = configure_weight_streaming(compiled, weight_streaming_budget)
            logger.info(
                f"Weight streaming: {self.weight_streaming['device_budget_bytes'] / 1024**3:.2f} GiB of "
                f"{self.weight_streaming['total_streamable_bytes'] / 1024**3:.2f} GiB streamable transformer weights "
                "kept on the GPU"
            )

        # The first execution triggers TensorRT-RTX just-in-time kernel compilation for this GPU.
        logger.info("Running the compiled transformer once to trigger TensorRT-RTX JIT compilation...")
        start = time.perf_counter()
        with torch.inference_mode():
            compiled(**sample_inputs)
        _synchronize(self.device)
        jit_seconds = time.perf_counter() - start

        self.compiled_shape = Flux3CompiledShape(
            batch_size=batch_size, height=height, width=width, max_prompt_tokens=max_tokens
        )
        return {"export": export_seconds, "compile": compile_seconds, "jit": jit_seconds}

    def infer(
        self,
        prompt: str,
        num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
        seed: int = 0,
        save_dir: Optional[str] = ".",
    ) -> tuple[list[Any], float]:
        """Generate images at the compiled shape. Returns the images and end-to-end generation time in seconds."""
        shape = self.compiled_shape
        if shape is None:
            raise RuntimeError("Call compile_transformer() before infer()")

        generator = torch.Generator(device=self.device).manual_seed(seed)
        _synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            images = self.pipe(
                prompt=prompt,
                num_images_per_prompt=shape.batch_size,
                height=shape.height,
                width=shape.width,
                num_inference_steps=num_inference_steps,
                max_sequence_length=shape.max_prompt_tokens,
                generator=generator,
                output="images",
            )
        _synchronize(self.device)
        seconds = time.perf_counter() - start

        if save_dir is not None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            for index, image in enumerate(images):
                path = Path(save_dir) / f"flux3_{seed}_{index}.png"
                image.save(path)
                logger.info(f"Saved {path}")
        return images, seconds

    def cleanup(self) -> None:
        self.pipe = None
        self.compiled_shape = None
        self.weight_streaming = None
        _free_memory(self.device)
