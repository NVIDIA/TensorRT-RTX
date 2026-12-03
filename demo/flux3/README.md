# FLUX 3 Image Klein FP8 with Torch-TensorRT-RTX

This demo generates images with [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) using its [FP8 transformer variant](https://huggingface.co/black-forest-labs/flux-3-image-klein/tree/main/variants/fp8r) accelerated by [Torch-TensorRT-RTX](https://pypi.org/project/torch-tensorrt-rtx/). It compiles the PyTorch transformer directly in two explicit steps:

1. `torch.export.export` captures the transformer as an `ExportedProgram`. [ModelOpt](https://github.com/NVIDIA/TensorRT-Model-Optimizer) emits its FP8 quantizers as TensorRT quantize and dequantize operations.
2. `torch_tensorrt.dynamo.compile` converts the exported graph into a single TensorRT-RTX engine that runs the quantized layers as FP8 matrix multiplications.

The compiled transformer is swapped into the Diffusers FLUX 3 modular pipeline, so the Qwen3-VL text encoder, scheduler, and VAE continue to run in PyTorch. FLUX 3 Image Klein is step-distilled and generates images in 16 denoising steps.

> **GPU Compatibility**: FP8 requires an Ada or Blackwell GPU. This demo is verified on an NVIDIA RTX PRO 6000 Blackwell Workstation Edition.

> **Model Access**: FLUX 3 Image Klein is a gated model released under the [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md). Accept the license on its Hugging Face page, then run `hf auth login` or pass `--hf-token`.

## Quick Start

Torch-TensorRT-RTX 2.15 requires Python 3.11 or later.

```bash
git clone https://github.com/NVIDIA/TensorRT-RTX.git
cd TensorRT-RTX

# Installs PyTorch, Torch-TensorRT-RTX, the matching TensorRT-RTX runtime, ModelOpt, and Diffusers with FLUX 3 support
python -m pip install -r demo/flux3/requirements.txt

# Standalone Python script
python demo/flux3/flux3_demo.py -h

# Interactive Jupyter notebook
jupyter notebook demo/flux3/flux3_demo.ipynb
```

The first run downloads the FP8 transformer (about 6 GB) and the text encoder, processor, and VAE (about 9 GB) into the cache directory. The BF16 transformer, the NVFP4 variant, and the prompt upsampler are not downloaded. The first run also calibrates the FP8 activation ranges, which takes under a minute and is cached for later runs. Generated images are saved as `flux3_<seed>_<index>.png` in the output directory.

> **Tip**: The [Jupyter notebook](./flux3_demo.ipynb) walks through each feature below with timings, memory usage, and generated images.

## Prompts

FLUX 3 Image Klein is trained on full scene captions that describe the medium, subject, setting, lighting, and camera. Its reference pipeline runs a separate 9B [prompt upsampler](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup) that expands short requests into such captions. This demo does not load the upsampler, so pass a full caption as the prompt, or expand a short request with any LLM first. A short prompt sent as typed gives generic images.

## Reference Performance

The notebook produced the following results on an NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GiB) at batch size 1,
1024x1024 resolution, and 16 denoising steps:

| Configuration                   | End-to-end image generation | GPU memory after generation |
| ------------------------------- | --------------------------: | --------------------------: |
| Full transformer weights on GPU |                      1.75 s |                   17.22 GiB |
| 30% weight-streaming budget     |                      2.09 s |                   14.03 GiB |

The 30% budget kept 1.56 GiB of the transformer's 5.21 GiB of streamable weights on the GPU. Generation time
includes text encoding, denoising, VAE decoding, and conversion to a PIL image, but excludes saving the image to
disk. GPU memory is device-wide usage after generation and after releasing unused PyTorch cache blocks; it is not
peak memory and can include allocations from other processes.

The same notebook recorded these compilation times:

| Phase                                                      | Cold runtime cache | Warm runtime cache |
| ---------------------------------------------------------- | -----------------: | -----------------: |
| `torch.export`                                             |            12.56 s |            12.61 s |
| `torch_tensorrt.dynamo.compile`                            |            56.78 s |            58.25 s |
| TensorRT-RTX JIT compilation + first transformer execution |             9.19 s |             0.54 s |

With the engine cache, a later run reused the cached engine and `torch_tensorrt.dynamo.compile` took 19.17 s. The first
run calibrated the FP8 activation ranges in 38.43 s.

These are single-run reference measurements rather than statistically sampled benchmark results. Performance and
memory usage vary with GPU, software versions, system load, prompt, and image settings.

## Parameters

### Image Generation Parameters

```bash
--prompt "Your full scene caption"       # Text prompt for generation
--height 1024                            # Image height, a multiple of 16 (default: 1024)
--width 1024                             # Image width, a multiple of 16 (default: 1024)
--batch-size 1                           # Batch size (default: 1)
--seed 0                                 # Random seed (default: 0)
--num-inference-steps 16                 # Denoising steps (default: 16)
--max-prompt-tokens 1280                 # Longest prompt the engine accepts, a multiple of 80 (default: 1280)
```

### Engine & Performance Options

```bash
--enable-engine-cache                    # Cache built engines and reuse them on later runs
--enable-runtime-cache                   # Cache JIT-compiled kernels and reuse them on later runs
--weight-streaming-budget 0.5            # Keep only this fraction of transformer weights in GPU memory
--verbose                                # Enable verbose logging
```

### Other Options

```bash
--cache-dir ./demo_cache                 # Cache directory (default: ./demo_cache)
--output-dir .                           # Directory for generated images (default: .)
--hf-token YOUR_HF_TOKEN                 # Hugging Face token with access to the gated model (optional)
```

## Example Commands

**Default Parameters Image Generation:**

```bash
python demo/flux3/flux3_demo.py
```

**Custom Prompt and Resolution:**

```bash
python demo/flux3/flux3_demo.py --height 768 --width 1344 --prompt "A wide photograph of a detailed cityscape at golden hour, glass towers catching warm light, long shadows across a busy avenue, a river in the foreground."
```

**Faster Startup with Runtime and Engine Caching:**

```bash
python demo/flux3/flux3_demo.py --enable-runtime-cache --enable-engine-cache --prompt "A black cat walking down a narrow, dimly lit alleyway in a large city at night, wet cobblestones reflecting a single warm streetlamp, cinematic photograph."
```

**Low VRAM with Weight Streaming:**

```bash
python demo/flux3/flux3_demo.py --weight-streaming-budget 0.3 --prompt "A serene forest scene at sunrise, tall pines and ferns, golden light filtering through morning mist, a small stream in the foreground."
```

## How It Works

### Loading the FP8 Checkpoint

The FP8 variant stores each quantized linear layer as a float8 weight with one scale per output channel, using the Black Forest Labs parameter layout, and scales activations per token at run time. TensorRT-RTX runs FP8 matrix multiplications with static per-tensor scales, so the demo:

1. Renames the parameters to the Diffusers `Flux3Transformer2DModel` layout and dequantizes the FP8 weights to BF16 with their per-channel scales.
2. Inserts ModelOpt FP8 quantizers with `modelopt.torch.quantization.quantize`.
3. Programs each weight quantizer's range from the layer's largest weight, re-quantizing the weights to FP8 per tensor.
4. Programs each activation quantizer's range from calibration (see below). Layers that the checkpoint keeps in BF16 stay unquantized.

### Calibrating FP8 Activation Ranges

On the first run, the demo generates one 1024x1024 image for each of 8 built-in calibration captions with FP8 weights and unquantized activations, and records the largest input of every FP8 layer. The ranges are saved to `<cache-dir>/calibration/` with the checkpoint revision in the file name, so later runs load them instead of calibrating again, and a new checkpoint revision is calibrated afresh. The reference-image layers, which text-to-image does not run, keep FP8 weights with unquantized activations.

### Compilation for an Image Shape and Any Prompt Length

The transformer engine is specialized to one image shape, determined by `--height`, `--width`, and `--batch-size`. To generate at a different image shape, compile a new engine. The demo records the exact inputs the pipeline passes to the transformer during a one-step warm-up run and uses them to export and compile the transformer.

Unlike FLUX.2, FLUX 3 pads each prompt to a multiple of 80 tokens rather than to a fixed length, and the padding is part of the model recipe, so prompts of different lengths produce text inputs of different lengths. The demo therefore exports the transformer with a dynamic text length and builds one engine that accepts every length from 80 tokens up to `--max-prompt-tokens`. Longer prompts are truncated to that length. Each transformer block splits its joint text-and-image sequence back into its parts; the demo rewrites these splits as slices in the exported graph, which TensorRT-RTX supports with a dynamic text length.

`CompiledFlux3Transformer` adapts the compiled module to the call signature the Diffusers pipeline expects. It supports the text-to-image path only; reference images and attention overrides are rejected.

### Reported Timings

| Phase                           | Description                                                                                                                                                                  |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| FP8 activation calibration      | First run only: generates one image per calibration caption to record activation ranges.                                                                                     |
| `torch.export`                  | Captures the transformer graph.                                                                                                                                              |
| `torch_tensorrt.dynamo.compile` | Converts the graph and builds the TensorRT-RTX engine.                                                                                                                       |
| TensorRT-RTX JIT compilation    | The first execution of the engine, where TensorRT-RTX compiles kernels specialized for the installed GPU. With a warm runtime cache, most kernels are loaded from the cache. |
| Image generation                | End-to-end pipeline time, including text encoding, all denoising steps, and VAE decoding.                                                                                    |

### Runtime Caching

`--enable-runtime-cache` stores the kernels TensorRT-RTX JIT-compiles for your GPU in `<cache-dir>/runtime.cache`. The cache is saved when the engine is released and loaded the next time an engine runs, which shortens JIT compilation on later runs. Without the flag, the demo runs without a runtime cache; note that Torch-TensorRT-RTX otherwise attaches its own runtime cache in the system temp directory by default.

### Engine Caching

`--enable-engine-cache` stores built engines under `<cache-dir>/torchtrt_engines/flux3/fp8/`. Later runs with the same image shape and maximum prompt length still load the checkpoint and export the transformer, but reuse the cached engine rather than building a new one. Cached engines must be refittable so that Torch-TensorRT can load the current weights and FP8 scales into them, so the engine cache disables the immutable-weights optimization.

### Weight Streaming

`--weight-streaming-budget` accepts a fraction in `[0, 1]`, builds a weight-streaming engine, and keeps only the requested fraction of the streamable transformer weights resident in GPU memory; the rest are streamed from host memory during execution. A budget of `0` streams the most weights (maximal offloading); `1` keeps all streamable weights on the GPU. Omitting the option disables weight streaming. Lower budgets reduce VRAM usage at the cost of slower denoising.

## Python API

Choose the image dimensions and batch size when compiling. Every `infer()` call uses that compiled shape, with any prompt up to the maximum length.

```python
from demo.flux3.flux3_pipeline import Flux3FP8TorchTensorRTPipeline

pipeline = Flux3FP8TorchTensorRTPipeline(
    cache_dir="./demo_cache", enable_runtime_cache=True, enable_engine_cache=True
)
pipeline.load()
pipeline.compile_transformer(batch_size=1, height=768, width=1344)

# Any prompt can be used with the compiled shape
images, seconds = pipeline.infer(
    prompt="An oil painting of a lighthouse on a rocky coast at dawn, waves breaking against dark rocks, "
    "thick impasto brushwork, a pale pink and gold sky.",
    seed=42,
)
images, seconds = pipeline.infer(
    prompt="A studio photograph of a steaming bowl of ramen on a dark wooden table, soft key light from the left, "
    "chopsticks resting on the rim, shallow depth of field.",
    seed=7,
)
```
