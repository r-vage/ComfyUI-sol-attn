# CPU regressions against the production H3 text-modulation node.

import copy
import importlib.util
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import torch

import h3_text_modulation as textmod

CONFIG = textmod._Config(0.2, 0.0, 1.0, 0.0, "none", 0.35, True)
SEGMENTS = [(0, 2, 1), (2, 3, 0), (3, 5, 4), (5, 7, 2), (7, 10, 3)]


def arguments(img, **options):
    return {"img": img, "mod_segments": SEGMENTS,
            "transformer_options": {"cond_or_uncond": [0], **options}}


def identity_block(args):
    return {"img": args["img"]}


class PackedStreamTests(unittest.TestCase):
    def test_language_only_preserves_storage_and_bf16_rounding(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(42)
                img = torch.randn(10, 32, dtype=dtype)
                original = img.clone()
                expected = img.clone()
                alpha = img.new_tensor(0.2)
                for start, stop in ((0, 2), (3, 5)):
                    expected[start:stop] = original[start:stop] + original[start:stop] * alpha
                pointer = img.data_ptr()
                run = textmod._TextModulationPatch(CONFIG)
                # A full-stream clone is the original allocator regression.
                with patch.object(torch.Tensor, "clone", side_effect=AssertionError("unexpected clone")):
                    out = run(arguments(img), {"original_block": identity_block})["img"]
                self.assertIs(out, img)
                self.assertEqual(out.data_ptr(), pointer)
                self.assertTrue(torch.equal(out, expected))

    def test_token_positions_skip_visual_and_audio_rows(self):
        for mode, weights in (("linear", [1.0, 0.75, 0.5, 0.25]),
                              ("exponential", [1.0, 0.25 ** (1 / 3), 0.25 ** (2 / 3), 0.25])):
            with self.subTest(mode=mode):
                img = torch.ones(10, 4)
                run = textmod._TextModulationPatch(replace(CONFIG, strength=1.0, token_weight_mode=mode, token_tail=0.25))
                out = run(arguments(img), {"original_block": identity_block})["img"]
                torch.testing.assert_close(out[[0, 1, 3, 4], 0], 1.0 + torch.tensor(weights))
                self.assertTrue(torch.equal(out[[2, 5, 6, 7, 8, 9]], torch.ones(6, 4)))

    def test_per_row_target_metadata_is_not_text(self):
        img = torch.ones(10, 4)
        args = arguments(img)
        args["mod_segments"] = [(0, 2, 1), (2, 3, torch.tensor([1])), (3, 10, torch.arange(7))]
        textmod._TextModulationPatch(CONFIG)(args, {"original_block": identity_block})
        self.assertTrue(torch.equal(img[2:], torch.ones(8, 4)))
        torch.testing.assert_close(img[:2], torch.full((2, 4), 1.2))

    def test_bypasses_keep_input_and_existing_callback(self):
        cases = [({"cond_or_uncond": [1]}, CONFIG),
                 ({"cond_or_uncond": None}, CONFIG),
                 ({"cond_or_uncond": [0, 1]}, CONFIG),
                 ({}, replace(CONFIG, strength=0.0)),
                 ({textmod._SIGMA_KEY: 0.1}, replace(CONFIG, sigma_start=0.4, sigma_end=0.6))]
        for options, config in cases:
            with self.subTest(options=options, config=config):
                img = torch.ones(10, 4)
                args = arguments(img, **options)
                args["mod_segments"] = None  # Bypasses must not inspect unused row metadata.
                previous = Mock(side_effect=lambda a, e: e["original_block"](a))
                out = textmod._TextModulationPatch(config, previous)(args, {"original_block": identity_block})
                self.assertIs(out["img"], img)
                self.assertTrue(torch.equal(img, torch.ones_like(img)))
                previous.assert_called_once()

    def test_existing_replacement_and_attention_callback_compose(self):
        attention = Mock(side_effect=lambda img: img * 3)
        img = torch.ones(10, 4)
        args = arguments(img)
        args["attention"] = attention

        def previous(a, extra):
            self.assertIs(a["attention"], attention)
            return extra["original_block"](a)

        def original(a):
            return {"img": a["attention"](a["img"])}

        out = textmod._TextModulationPatch(CONFIG, previous)(args, {"original_block": original})
        torch.testing.assert_close(out["img"][[0, 1, 3, 4]], torch.full((4, 4), 3.6))
        attention.assert_called_once()

    def test_invalid_metadata_fails_before_mutation(self):
        for segments in (None, [(0, 2, 1), (1, 10, 0)], [(0, 11, 1)], [(0, 2, True)],
                         [(0, 2, 1), (2, 10, torch.ones(8))], [(0, 2, 1), (2, 10, torch.arange(7))]):
            with self.subTest(segments=segments):
                img = torch.ones(10, 4)
                args = arguments(img)
                args["mod_segments"] = segments
                with self.assertRaises((ValueError, TypeError)):
                    textmod._TextModulationPatch(CONFIG)(args, {"original_block": identity_block})
                self.assertTrue(torch.equal(img, torch.ones_like(img)))

    def test_autograd_rejected_before_mutation(self):
        img = torch.ones(10, 4, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "non-autograd"):
            textmod._TextModulationPatch(CONFIG)(arguments(img), {"original_block": identity_block})
        self.assertTrue(torch.equal(img, torch.ones_like(img)))


class ScheduleTests(unittest.TestCase):
    def test_hard_window_and_smooth_shoulders(self):
        hard = replace(CONFIG, sigma_start=0.4, sigma_end=0.6)
        for sigma, expected in ((0.39, 0), (0.4, 1), (0.5, 1), (0.6, 1), (0.61, 0)):
            self.assertEqual(textmod._window_gain(sigma, hard), expected)
        ramp = replace(hard, sigma_ramp=0.2)
        for sigma, expected in ((0.2, 0), (0.3, 0.5), (0.5, 1), (0.7, 0.5), (0.8, 0)):
            self.assertAlmostEqual(textmod._window_gain(sigma, ramp), expected)
        self.assertEqual(textmod._window_gain(0.0, replace(ramp, sigma_start=0.0)), 1.0)
        self.assertEqual(textmod._window_gain(1.0, replace(ramp, sigma_end=1.0)), 1.0)

    def test_each_run_uses_its_own_schedule_and_leaves_options_unchanged(self):
        wrapper = textmod._SigmaWrapper()
        for schedule, sigma, expected in (([1000, 500, 0], 500, 0.5), ([10, 5, 0], 10, 1.0), ([0], 0, 0.0)):
            options = {"sample_sigmas": torch.tensor(schedule)}
            params = {"input": None, "timestep": torch.tensor([sigma]),
                      "c": {"transformer_options": options}, "cond_or_uncond": [0]}
            def model(x, timestep, **c):
                return c["transformer_options"][textmod._SIGMA_KEY]
            self.assertEqual(wrapper(model, params), expected)
            self.assertNotIn(textmod._SIGMA_KEY, options)
        self.assertEqual(list(wrapper.buffers()), [])

    def test_previous_wrapper_changes_are_seen_at_actual_model_call(self):
        def previous(model, params):
            c = dict(params["c"])
            c["transformer_options"] = {"sample_sigmas": torch.tensor([20.0, 0.0]), "cond_or_uncond": [1]}
            return model(params["input"], torch.tensor([5.0]), **c)
        wrapper = textmod._SigmaWrapper(previous)
        options = wrapper(lambda x, t, **c: c["transformer_options"],
                          {"input": None, "timestep": torch.tensor([999.0]), "c": {}, "cond_or_uncond": [0]})
        self.assertEqual(options[textmod._SIGMA_KEY], 0.25)
        self.assertEqual(options["cond_or_uncond"], [1])

    def test_missing_schedule_does_not_guess_from_a_previous_run(self):
        self.assertEqual(textmod._window_gain(None, CONFIG), 1.0)
        with self.assertRaisesRegex(ValueError, "sample_sigmas"):
            textmod._window_gain(None, replace(CONFIG, sigma_start=0.5))

    def test_previous_module_device_movement_and_cleanup_are_preserved(self):
        previous = torch.nn.Module()
        previous.register_buffer("weight", torch.ones(1))
        previous.cleanup = Mock()
        wrapper = textmod._SigmaWrapper(previous).to(dtype=torch.float64)
        self.assertEqual(previous.weight.dtype, torch.float64)
        wrapper.cleanup()
        previous.cleanup.assert_called_once()


class MiniMaxH3Model:
    blocks = [None] * 50


class ModelPatcher:
    def __init__(self):
        self.model_options = {"transformer_options": {}}
        self.diffusion = MiniMaxH3Model()

    def get_model_object(self, name):
        return self.diffusion

    def clone(self):
        result = copy.copy(self)
        result.model_options = copy.deepcopy(self.model_options)
        return result

    def set_model_unet_function_wrapper(self, wrapper):
        self.model_options["model_function_wrapper"] = wrapper

    def set_model_patch_replace(self, replacement, namespace, kind, index):
        options = self.model_options["transformer_options"]
        options.setdefault("patches_replace", {}).setdefault(namespace, {})[(kind, index)] = replacement


class NodeTests(unittest.TestCase):
    def test_registration_survives_unavailable_attention_modules(self):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("sol_without_attention", root / "__init__.py",
                                                     submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        unavailable = {spec.name: module, f"{spec.name}.nodes": None, f"{spec.name}.minimax": None}
        with patch.dict(sys.modules, unavailable), self.assertLogs(spec.name, level="WARNING"):
            spec.loader.exec_module(module)
        self.assertIn("MiniMaxH3DiffAidTextModulation", module.NODE_CLASS_MAPPINGS)

    def test_disabled_or_zero_strength_returns_original_model(self):
        model = object()
        for kwargs in ({"enabled": False}, {"strength": 0.0}):
            self.assertIs(textmod.MiniMaxH3DiffAidTextModulation().patch(model, **kwargs)[0], model)

    def test_node_scopes_patches_to_clone_and_selected_blocks(self):
        model = ModelPatcher()
        def existing(a, e):
            return e["original_block"](a)
        model.set_model_patch_replace(existing, "dit", "double_block", 0)
        result, = textmod.MiniMaxH3DiffAidTextModulation().patch(model)
        replacements = result.model_options["transformer_options"]["patches_replace"]["dit"]
        self.assertEqual(set(replacements), {("double_block", i) for i in (0, 12, 24, 36, 49)})
        self.assertIs(replacements[("double_block", 0)].previous, existing)
        self.assertNotIn("model_function_wrapper", model.model_options)
        self.assertIs(model.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)], existing)

    def test_invalid_indices_settings_and_model(self):
        node = textmod.MiniMaxH3DiffAidTextModulation()
        for kwargs in ({"block_indices": "0"}, {"block_indices": "51"}, {"block_indices": ""},
                       {"block_indices": "1-5"}, {"sigma_start": 0.8, "sigma_end": 0.2},
                       {"strength": float("nan")}, {"token_weight_mode": "unknown"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                node.patch(ModelPatcher(), **kwargs)
        model = ModelPatcher()
        model.diffusion = object()
        with self.assertRaisesRegex(ValueError, "native MiniMax H3"):
            node.patch(model)
        self.assertEqual(textmod._block_indices("1, 13; 13 50", 50), (0, 12, 49))


if __name__ == "__main__":
    unittest.main()
