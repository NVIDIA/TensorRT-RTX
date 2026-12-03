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
CPU-only tests for the FLUX 3 demo's checkpoint conversion, FP8 calibration, transformer adapter, compile options,
and inference. These do not require Torch-TensorRT-RTX or model weights.
"""

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent.parent / "flux3"))

import flux3_demo
from flux3_demo import max_prompt_tokens, weight_streaming_budget
from flux3_pipeline import (
    PROMPT_LENGTH_AXES,
    TRANSFORMER_INPUT_NAMES,
    CompiledFlux3Transformer,
    Flux3CompiledShape,
    Flux3FP8TorchTensorRTPipeline,
    _split_with_sizes_as_slices,
    _write_text_atomically,
    convert_fp8_state_dict,
    dequantize_fp8_state_dict,
    prompt_length_range,
    record_input_amax,
    torchtrt_compile_options,
)


class TestCheckpointConversion:
    def test_module_names_are_mapped(self):
        tensor = torch.ones(2)
        converted = convert_fp8_state_dict(
            {
                "txt_in.weight": tensor,
                "time_in.in_layer.weight": tensor,
                "ref_time_in.out_layer.weight": tensor,
                "emb_in.image.weight": tensor,
                "content_mode_blocks.image.0.q_proj.weight": tensor,
                "content_mode_blocks.image.0.norm.key_norm.scale": tensor,
                "single_blocks.3.attn_out.weight": tensor,
                "single_blocks.3.mlp_in.weight": tensor,
                "single_stream_modulations.txt.lin.weight": tensor,
                "final_layer.image.linear.weight": tensor,
            }
        )

        assert set(converted) == {
            "context_embedder.weight",
            "timestep_embedder.linear_1.weight",
            "target_timestep_embedder.linear_2.weight",
            "x_embedders.image.weight",
            "mode_blocks.image.0.attn.to_q.weight",
            "mode_blocks.image.0.attn.norm_k.weight",
            "single_transformer_blocks.3.attn.to_out.0.weight",
            "single_transformer_blocks.3.ff.linear_in.weight",
            "single_stream_modulations.txt.linear.weight",
            "proj_out.weight",
        }

    def test_weight_scales_follow_their_layers(self):
        converted = convert_fp8_state_dict(
            {
                "single_blocks.0.q_proj.weight": torch.ones(2, 2),
                "single_blocks.0.q_proj.weight_scale": torch.ones(2),
            }
        )

        assert set(converted) == {
            "single_transformer_blocks.0.attn.to_q.weight",
            "single_transformer_blocks.0.attn.to_q.weight_scale",
        }

    def test_final_modulation_is_reordered_to_scale_shift(self):
        shift = torch.zeros(2, 3)
        scale = torch.ones(2, 3)
        converted = convert_fp8_state_dict({"final_layer.image.adaLN_modulation.1.weight": torch.cat([shift, scale])})
        torch.testing.assert_close(converted["norm_out.linear.weight"], torch.cat([scale, shift]))

    def test_training_only_heads_are_skipped(self):
        assert convert_fp8_state_dict({"repa_projectors.0.weight": torch.ones(1)}) == {}

    def test_unknown_tensor_is_rejected(self):
        with pytest.raises(ValueError, match="Unrecognized"):
            convert_fp8_state_dict({"single_blocks.0.q_proj.input_scale": torch.ones(1)})


class TestFP8Dequantization:
    def test_per_channel_fp8_weights_are_dequantized(self):
        fp8_weight = torch.tensor([[1.0, -2.0], [0.5, 4.0]]).to(torch.float8_e4m3fn)
        weights, fp8_layers = dequantize_fp8_state_dict(
            {
                "layer.weight": fp8_weight,
                "layer.weight_scale": torch.tensor([0.5, 2.0]),
                "norm.weight": torch.ones(2),
            },
            torch.bfloat16,
        )

        assert fp8_layers == ["layer"]
        assert set(weights) == {"layer.weight", "norm.weight"}
        assert all(value.dtype == torch.bfloat16 for value in weights.values())
        torch.testing.assert_close(weights["layer.weight"].float(), torch.tensor([[0.5, -1.0], [1.0, 8.0]]))

    def test_unexpected_scale_layout_is_rejected(self):
        with pytest.raises(ValueError, match="Unexpected FP8 layout"):
            dequantize_fp8_state_dict(
                {
                    "layer.weight": torch.ones(2, 2).to(torch.float8_e4m3fn),
                    "layer.weight_scale": torch.tensor(0.5),
                },
                torch.bfloat16,
            )


class TestFP8Calibration:
    def test_input_ranges_are_the_largest_absolute_input(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
        with record_input_amax(model, ["0"]) as amax:
            model(torch.tensor([[1.0, -3.0]]))
            model(torch.tensor([[2.0, 0.5]]))

        assert set(amax) == {"0"}
        assert amax["0"].item() == 3.0
        # Hooks are removed when the context exits.
        model(torch.tensor([[10.0, 0.0]]))
        assert amax["0"].item() == 3.0

    def test_calibrated_ranges_program_modelopt_quantizers(self):
        mtq = pytest.importorskip("modelopt.torch.quantization")
        from flux3_pipeline import configure_fp8_quantizers

        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4))
        with torch.no_grad():
            model[0].weight.fill_(0.25)
            model[0].weight[0, 0] = -1.5
        mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop=None)

        assert configure_fp8_quantizers(model, ["0", "2"], {"0": 3.0}) == 2
        assert model[0].weight_quantizer.amax.item() == 1.5
        assert model[0].input_quantizer.amax.item() == 3.0
        assert model[0].input_quantizer.is_enabled
        # An FP8 layer without a calibrated range keeps FP8 weights and unquantized activations.
        assert model[2].weight_quantizer.is_enabled
        assert not model[2].input_quantizer.is_enabled
        # Layers stored in BF16 by the checkpoint are not quantized.
        assert not model[1].weight_quantizer.is_enabled
        assert not model[1].input_quantizer.is_enabled

    def test_calibration_mode_disables_activation_quantizers(self):
        mtq = pytest.importorskip("modelopt.torch.quantization")
        from flux3_pipeline import configure_fp8_quantizers

        model = nn.Sequential(nn.Linear(4, 4))
        mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop=None)

        assert configure_fp8_quantizers(model, ["0"], None) == 1
        assert model[0].weight_quantizer.is_enabled
        assert not model[0].input_quantizer.is_enabled


class TestPromptLength:
    def test_engine_accepts_every_window_up_to_the_maximum(self):
        assert prompt_length_range(1280) == (80, 400, 1280)
        assert prompt_length_range(160) == (80, 160, 160)

    @pytest.mark.parametrize("tokens", [0, 100, -80])
    def test_maximum_must_be_a_multiple_of_the_window(self, tokens):
        with pytest.raises(ValueError, match="multiple of 80"):
            prompt_length_range(tokens)

    @pytest.mark.parametrize("value", ["80", "1280"])
    def test_cli_accepts_supported_lengths(self, value):
        assert max_prompt_tokens(value) == int(value)

    @pytest.mark.parametrize("value", ["0", "100", "-80"])
    def test_cli_rejects_invalid_lengths(self, value):
        with pytest.raises(argparse.ArgumentTypeError, match="multiple of 80"):
            max_prompt_tokens(value)

    def test_dynamic_splits_become_slices(self):
        joint = torch.arange(10).reshape(1, 10)
        text, image = _split_with_sizes_as_slices(joint, [3, 7], dim=1)

        torch.testing.assert_close(text, joint[:, :3])
        torch.testing.assert_close(image, joint[:, 3:])


class _FlatCompiled(nn.Module):
    def forward(self, hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids, target_timestep):
        assert hidden_states.is_contiguous()
        assert timestep.stride() == (1,)
        return (hidden_states + 1,)


class _FakeTorchTensorRTModule(_FlatCompiled):
    """Stands in for the bare engine that full compilation can return; it accepts positional inputs only."""

    def forward(self, *inputs):
        return super().forward(*inputs)


def _adapter() -> CompiledFlux3Transformer:
    source = SimpleNamespace(config=SimpleNamespace(in_channels=128))
    return CompiledFlux3Transformer(_FlatCompiled(), source, dtype=torch.bfloat16, device="cpu")


def _inputs() -> dict[str, torch.Tensor]:
    return {
        # The pipeline passes packed latents as a non-contiguous view and expands timesteps with stride 0.
        "hidden_states": torch.zeros(1, 128, 16).transpose(1, 2),
        "encoder_hidden_states": torch.zeros(1, 80, 32),
        "timestep": torch.ones(1).expand(1),
        "img_ids": torch.zeros(16, 4),
        "txt_ids": torch.zeros(80, 4),
        "target_timestep": torch.full((1,), 0.5).expand(1),
    }


class TestCompiledFlux3Transformer:
    def test_adapter_restores_the_pipeline_contract(self):
        adapter = _adapter()
        inputs = _inputs()

        output = adapter(**inputs, attention_kwargs=None, return_dict=False)
        assert len(output) == 1
        torch.testing.assert_close(output[0], inputs["hidden_states"] + 1)
        assert adapter.dtype == torch.bfloat16
        assert adapter.device == torch.device("cpu")
        assert adapter.config.in_channels == 128

    def test_adapter_rejects_reference_images(self):
        with pytest.raises(NotImplementedError, match="text-to-image"):
            _adapter()(**_inputs(), image_cond_hidden_states=torch.zeros(1, 16, 128), return_dict=False)

    def test_adapter_rejects_attention_overrides(self):
        with pytest.raises(NotImplementedError, match="attention"):
            _adapter()(**_inputs(), attention_kwargs={"scale": 1.0}, return_dict=False)

    def test_adapter_requires_the_target_timestep(self):
        inputs = _inputs()
        del inputs["target_timestep"]
        with pytest.raises(ValueError, match="target_timestep"):
            _adapter()(**inputs, return_dict=False)


class TestTorchTensorRTCompileOptions:
    @pytest.mark.parametrize("enable_weight_streaming", [False, True])
    def test_default_options_build_immutable_full_graph_engines(self, enable_weight_streaming):
        options = torchtrt_compile_options(None, enable_weight_streaming=enable_weight_streaming)

        assert options["require_full_compilation"] is True
        assert options["offload_module_to_cpu"] is True
        assert options["immutable_weights"] is True
        assert "engine_cache_dir" not in options
        assert options["enable_weight_streaming"] is enable_weight_streaming

    def test_engine_cache_requires_refittable_engines(self, tmp_path):
        cache_dir = tmp_path / "engines"
        options = torchtrt_compile_options(cache_dir, enable_weight_streaming=True)

        assert cache_dir.is_dir()
        assert options["cache_built_engines"] is True
        assert options["reuse_cached_engines"] is True
        assert options["engine_cache_dir"] == str(cache_dir)
        assert options["immutable_weights"] is False
        assert options["enable_weight_streaming"] is True


class _FakeInput(SimpleNamespace):
    @classmethod
    def from_tensor(cls, tensor):
        return cls(shape=tuple(tensor.shape))


class TestCompilation:
    @pytest.fixture(params=[_FlatCompiled, _FakeTorchTensorRTModule], ids=["graph_module", "bare_engine"])
    def compilation(self, monkeypatch, request):
        pipeline = Flux3FP8TorchTensorRTPipeline(device="cpu")
        transformer = request.param()
        transformer.config = SimpleNamespace(in_channels=128)
        components = {"transformer": transformer}
        pipeline.pipe = SimpleNamespace(
            transformer=transformer, update_components=lambda **kwargs: components.update(kwargs)
        )
        context = SimpleNamespace(total_device_budget=1000, device_budget=1000)
        calls = {}

        def compile_transformer(_exported_program, **options):
            calls["options"] = options
            return transformer

        def export(*args, **kwargs):
            calls["export"] = kwargs
            return SimpleNamespace(run_decompositions=lambda table: calls.setdefault("decompositions", table))

        monkeypatch.setitem(
            sys.modules,
            "torch_tensorrt",
            SimpleNamespace(
                Input=_FakeInput,
                dynamo=SimpleNamespace(compile=compile_transformer),
                runtime=SimpleNamespace(weight_streaming=lambda _compiled: context),
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "torch_tensorrt.dynamo.runtime",
            SimpleNamespace(TorchTensorRTModule=_FakeTorchTensorRTModule),
        )
        monkeypatch.setitem(
            sys.modules,
            "modelopt.torch.quantization.utils",
            SimpleNamespace(export_torch_mode=nullcontext),
        )
        monkeypatch.setattr(torch.export, "export", export)
        monkeypatch.setattr("flux3_pipeline.configure_runtime_cache", lambda *args: None)
        monkeypatch.setattr(
            pipeline,
            "_capture_transformer_inputs",
            lambda *args: {name: value.contiguous() for name, value in _inputs().items()},
        )
        return pipeline, context, calls, components

    @pytest.mark.parametrize("budget", [None, 0.0, 0.3, 1.0])
    def test_compilation_applies_the_requested_budget(self, compilation, budget):
        pipeline, context, calls, components = compilation

        pipeline.compile_transformer(weight_streaming_budget=budget)

        assert calls["options"]["enable_weight_streaming"] is (budget is not None)
        if budget is None:
            assert pipeline.weight_streaming is None
            assert context.device_budget == 1000
        else:
            assert context.device_budget == int(1000 * budget)
            assert pipeline.weight_streaming == {
                "total_streamable_bytes": 1000,
                "device_budget_bytes": int(1000 * budget),
            }
        # A bare engine is wrapped so the adapter can call it with keyword inputs.
        output = components["transformer"](**_inputs(), return_dict=False)
        torch.testing.assert_close(output[0], _inputs()["hidden_states"] + 1)

    def test_text_length_is_dynamic_and_the_image_shape_is_fixed(self, compilation):
        pipeline, _, calls, _ = compilation

        pipeline.compile_transformer(height=768, width=1344, max_prompt_tokens=640)

        dynamic_shapes = calls["export"]["dynamic_shapes"]
        assert list(dynamic_shapes) == TRANSFORMER_INPUT_NAMES
        for name in TRANSFORMER_INPUT_NAMES:
            if name in PROMPT_LENGTH_AXES:
                (dim,) = dynamic_shapes[name].values()
                assert list(dynamic_shapes[name]) == [PROMPT_LENGTH_AXES[name]]
                assert (dim.min, dim.max) == (80, 640)
            else:
                assert dynamic_shapes[name] is None
        text_input = calls["options"]["kwarg_inputs"]["encoder_hidden_states"]
        assert (text_input.min_shape[1], text_input.opt_shape[1], text_input.max_shape[1]) == (80, 400, 640)
        assert calls["options"]["kwarg_inputs"]["hidden_states"].shape == (1, 16, 128)
        assert torch.ops.aten.split_with_sizes.default in calls["decompositions"]
        assert pipeline.compiled_shape == Flux3CompiledShape(
            batch_size=1, height=768, width=1344, max_prompt_tokens=640
        )

    def test_single_window_compiles_with_a_static_text_length(self, compilation):
        pipeline, _, calls, _ = compilation

        pipeline.compile_transformer(max_prompt_tokens=80)

        assert calls["export"]["dynamic_shapes"] == {name: None for name in TRANSFORMER_INPUT_NAMES}
        for name in PROMPT_LENGTH_AXES:
            text_input = calls["options"]["kwarg_inputs"][name]
            assert isinstance(text_input, _FakeInput)
            assert text_input.shape == tuple(_inputs()[name].shape)
        assert pipeline.compiled_shape.max_prompt_tokens == 80

    @pytest.mark.parametrize("budget", [-0.1, 1.1, float("nan"), float("inf"), float("-inf")])
    def test_compilation_rejects_invalid_budgets(self, compilation, budget):
        pipeline, _, calls, _ = compilation

        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            pipeline.compile_transformer(weight_streaming_budget=budget)

        assert not calls

    def test_compilation_rejects_invalid_prompt_lengths(self, compilation):
        pipeline, _, calls, _ = compilation

        with pytest.raises(ValueError, match="multiple of 80"):
            pipeline.compile_transformer(max_prompt_tokens=100)

        assert not calls

    @pytest.mark.parametrize("height, width", [(0, 1024), (1024, 0), (-16, 1024), (1024, 1000)])
    def test_compilation_rejects_invalid_image_sizes(self, compilation, height, width):
        pipeline, _, calls, _ = compilation

        with pytest.raises(ValueError, match="positive multiples of 16"):
            pipeline.compile_transformer(height=height, width=width)

        assert not calls
        assert pipeline.compiled_shape is None


class TestCli:
    @pytest.mark.parametrize("size_args", [["--height", "0"], ["--width", "-16"], ["--height", "1000"]])
    def test_cli_rejects_invalid_image_sizes_before_loading(self, monkeypatch, capsys, size_args):
        def unexpected_pipeline(*args, **kwargs):
            raise AssertionError("The pipeline must not be created for invalid arguments")

        monkeypatch.setattr(flux3_demo, "Flux3FP8TorchTensorRTPipeline", unexpected_pipeline)
        monkeypatch.setattr(sys, "argv", ["flux3_demo.py", *size_args])

        with pytest.raises(SystemExit) as exit_info:
            flux3_demo.main()

        assert exit_info.value.code == 2
        assert "positive multiples of 16" in capsys.readouterr().err


class TestCalibrationCacheWrite:
    def test_write_replaces_the_file_and_leaves_no_temporary_file(self, tmp_path):
        path = tmp_path / "calibration.json"
        path.write_text("old")

        _write_text_atomically(path, '{"input_amax": {}}')

        assert path.read_text() == '{"input_amax": {}}'
        assert [child.name for child in tmp_path.iterdir()] == ["calibration.json"]

    def test_failed_write_keeps_the_previous_file(self, tmp_path, monkeypatch):
        path = tmp_path / "calibration.json"
        path.write_text("old")

        def fail(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="disk full"):
            _write_text_atomically(path, "new")

        assert path.read_text() == "old"
        assert [child.name for child in tmp_path.iterdir()] == ["calibration.json"]


class TestWeightStreamingBudget:
    @pytest.mark.parametrize("value", ["0", "0.3", "1"])
    def test_cli_accepts_supported_budgets(self, value):
        assert weight_streaming_budget(value) == float(value)

    @pytest.mark.parametrize("value", ["-0.1", "1.1", "nan", "inf", "-inf"])
    def test_cli_rejects_invalid_budgets(self, value):
        with pytest.raises(argparse.ArgumentTypeError, match=r"\[0, 1\]"):
            weight_streaming_budget(value)


class TestFlux3Inference:
    def test_inference_requires_compilation(self):
        pipeline = Flux3FP8TorchTensorRTPipeline(device="cpu")

        with pytest.raises(RuntimeError, match="Call compile_transformer"):
            pipeline.infer(prompt="A lighthouse", save_dir=None)

    def test_inference_uses_the_compiled_shape(self):
        pipeline = Flux3FP8TorchTensorRTPipeline(device="cpu")
        pipeline.compiled_shape = Flux3CompiledShape(batch_size=2, height=768, width=1344, max_prompt_tokens=640)
        images = [object(), object()]
        calls = []

        def generate(**kwargs):
            assert torch.is_inference_mode_enabled()
            calls.append(kwargs)
            return images

        pipeline.pipe = generate
        result, seconds = pipeline.infer(prompt="A lighthouse", num_inference_steps=6, seed=42, save_dir=None)

        assert result is images
        assert seconds >= 0
        assert len(calls) == 1
        assert calls[0]["prompt"] == "A lighthouse"
        assert calls[0]["height"] == 768
        assert calls[0]["width"] == 1344
        assert calls[0]["num_images_per_prompt"] == 2
        assert calls[0]["num_inference_steps"] == 6
        # Longer prompts are truncated to the longest window the engine accepts.
        assert calls[0]["max_sequence_length"] == 640
        assert calls[0]["output"] == "images"
        assert calls[0]["generator"].initial_seed() == 42
