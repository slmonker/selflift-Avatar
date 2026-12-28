"""CPU checks for the built-in H3-Causal-Upsampler lift path.

Run with the ComfyUI Python from the plugin folder:
    python tests/test_causal_upscaler.py -q
"""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
_ARGV = list(sys.argv)
import test_avatar as base
sys.argv = _ARGV

h3_upscaler = base.h3_upscaler
nodes = base.nodes
torch = base.torch
CausalVideoLatentResizer = h3_upscaler.CausalVideoLatentResizer


class CausalLoaderTests(unittest.TestCase):
    def test_detection_is_by_weight_keys(self):
        good = {
            "resizer.conv_in.weight": torch.zeros(1),
            "temporal_blocks.0.dwconv.weight": torch.zeros(1),
        }
        self.assertTrue(h3_upscaler._is_causal_state_dict(good))
        self.assertFalse(h3_upscaler._is_causal_state_dict({"conv_in.weight": torch.zeros(1)}))

    def test_node_schema_and_backward_compatible_default(self):
        schema = nodes.SelfLiftAvatarH3Sampler.INPUT_TYPES()
        choices, config = schema["optional"]["causal_chunk_size"]
        self.assertEqual(choices, ["5", "1"])
        self.assertEqual(config["default"], "5")
        self.assertIn("causal_chunk_size", nodes.SelfLiftAvatarH3SpatialAnchoredSampler.INPUT_TYPES()["optional"])
        self.assertEqual(set(base.plugin.NODE_CLASS_MAPPINGS), {
            "SelfLiftAvatarH3Sampler",
            "SelfLiftAvatarH3SpatialAnchoredSampler",
            "SelfLiftAvatarImageSampler",
            "SelfLiftAvatarH3TST",
        })
        with patch.object(h3_upscaler, "list_upscaler_models", return_value=[
            "H3-Causal-Upsampler/model.safetensors",
            "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        ]):
            values, config = nodes._upscaler_input()
        self.assertEqual(config["default"], "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors")
        self.assertIn("H3-Causal-Upsampler/model.safetensors", values)
        with patch.object(h3_upscaler, "list_upscaler_models", return_value=[
            "H3-Causal-Upsampler/model.safetensors",
        ]):
            _values, config = nodes._upscaler_input()
        self.assertEqual(config["default"], "H3-Causal-Upsampler/model.safetensors")

    def test_installed_real_checkpoint_loads(self):
        path = (Path(base.ROOT) / "models" / "latent_upscale_models" /
                "H3-Causal-Upsampler" / "model.safetensors")
        if not path.exists():
            self.skipTest("H3-Causal-Upsampler weights are not installed in models/latent_upscale_models")
        device = torch.device("cpu")
        h3_upscaler._model_cache.clear()
        with patch.object(h3_upscaler.folder_paths, "get_folder_paths",
                          side_effect=lambda folder: [str(path.parent.parent)]):
            patcher = h3_upscaler._load_model("H3-Causal-Upsampler/model.safetensors", device)
        model = patcher.model
        self.assertIsInstance(model, CausalVideoLatentResizer)
        self.assertFalse(model.training)
        self.assertEqual(model.resizer.conv_in.out_channels, 640)
        self.assertEqual(len(model.temporal_blocks), 2)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 182_140_312)

        # Renamed checkpoints are detected by their weights, not path/name.
        renamed = "renamed-causal-test.safetensors"
        renamed_path = path.parent.parent / renamed
        os.link(path, renamed_path)
        h3_upscaler._model_cache.clear()
        try:
            with patch.object(h3_upscaler.folder_paths, "get_folder_paths",
                              side_effect=lambda folder: [str(path.parent.parent)]):
                renamed_patcher = h3_upscaler._load_model(renamed, device)
            self.assertIsInstance(renamed_patcher.model, CausalVideoLatentResizer)
        finally:
            renamed_path.unlink(missing_ok=True)
        h3_upscaler._model_cache.clear()


class CausalLifterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        cls.model = CausalVideoLatentResizer(
            channels=32, blocks=4, embed_dim=32, dropout=0.0
        ).eval().requires_grad_(False)

    def test_matches_official_raw_normalized_latent_reference(self):
        z = torch.randn(1, 24, 7, 3, 4)
        # Regression: the official Causal node consumes the sampler's
        # normalized H3 latent directly. Do not apply LBH's extra mean/std.
        with torch.no_grad():
            expected = self.model(z, chunk_size=None)
        for chunk_size in ("5", "1"):
            actual = h3_upscaler._causal_latent_lift(
                self.model, z, (6, 8), "small-causal", chunk_size
            )
            self.assertEqual(actual.shape, (1, 24, 7, 6, 8))
            self.assertEqual(actual.dtype, torch.float32)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    def test_state_does_not_leak_between_calls(self):
        z = torch.randn(1, 24, 6, 3, 3)
        once = h3_upscaler._causal_latent_lift(self.model, z, (6, 6), "small", "5")
        twice = h3_upscaler._causal_latent_lift(self.model, z, (6, 6), "small", "5")
        self.assertTrue(torch.equal(once, twice))

    def test_requires_exact_2x_and_h3_video_channels(self):
        z = torch.randn(1, 24, 2, 3, 4)
        with self.assertRaisesRegex(ValueError, "exact 2x"):
            h3_upscaler._causal_latent_lift(self.model, z, (8, 8), "small", "5")
        with self.assertRaisesRegex(ValueError, "1 or 5"):
            h3_upscaler._causal_latent_lift(self.model, z, (6, 8), "small", "3")
        with self.assertRaisesRegex(ValueError, r"\[B,24,T,H,W\]"):
            h3_upscaler._causal_latent_lift(self.model, z[:, :3], (6, 8), "small", "5")

    def test_learned_latent_lift_routes_the_causal_model(self):
        z = torch.randn(1, 24, 5, 3, 4)
        patcher = base.SimpleNamespace(model=self.model)
        with patch.object(h3_upscaler, "_load_model", return_value=patcher), \
                patch.object(h3_upscaler.comfy.model_management, "load_models_gpu", return_value=None), \
                patch.object(h3_upscaler, "_causal_memory_required", return_value=1234) as memory:
            out = h3_upscaler.learned_latent_lift(
                z, (6, 8), "small-causal", device=torch.device("cpu"), causal_chunk_size="1"
            )
        self.assertEqual(out.shape, (1, 24, 5, 6, 8))
        memory.assert_called_once()


if __name__ == "__main__":
    unittest.main()
