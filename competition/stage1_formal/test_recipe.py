"""Check that the full stage-1 run preserves the tested reward and prompt protocols."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from competition.stage1_formal.recipe import SMOKE_RECIPE, formal_recipe


class FormalRecipeTest(unittest.TestCase):
    def test_launcher_leaves_fresh_checkpoint_directory_empty(self):
        launcher = Path(__file__).with_name("train.sh")
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch).resolve()
            output = root / "runs" / "epoch"
            python = root / "python"
            python.write_text(
                '#!/bin/sh\n[ "$2" = competition.stage1_smoke.prepare_data ] && exit 0\nexec "$REAL_PYTHON" "$@"\n'
            )
            torchrun = root / "torchrun"
            torchrun.write_text('#!/bin/sh\nset -eu\ntest -f "$4"\ntest "$5" = --resume_from_checkpoint=true\n')
            for executable in (python, torchrun):
                executable.chmod(0o700)
            env = dict(
                os.environ,
                PATH=f"{root}{os.pathsep}{os.environ['PATH']}",
                REAL_PYTHON=sys.executable,
                HALO_ROOT=str(launcher.resolve().parents[2]),
                SUPERQ_OUTPUT_DIR=f"{output}/",
                WHITECIRCLE_API_KEY="test",
            )
            subprocess.run(["bash", str(launcher), "--resume_from_checkpoint=true"], env=env, check=True)
            self.assertFalse(output.exists())
            self.assertEqual(
                yaml.safe_load(output.with_suffix(".stage1-recipe.yaml").read_text())["output_dir"], str(output)
            )

    def test_one_epoch_and_durable_checkpoints(self):
        cfg = formal_recipe(Path("/persist/run"), "trainer-peer")
        microbatch = cfg["per_device_train_batch_size"]
        accumulation = cfg["gradient_accumulation_steps"]
        self.assertEqual((microbatch, accumulation), (2, 2))
        self.assertIsNone(cfg.get("steps_per_generation"))
        self.assertIsNone(cfg.get("generation_batch_size"))
        # With both options unset, TRL generates and scores one complete round per optimizer step.
        round_size = 2 * microbatch * accumulation
        self.assertEqual(round_size, 8)
        self.assertEqual(cfg["max_steps"] * round_size // cfg["num_generations"], 48)
        self.assertEqual((cfg["num_generations"], cfg["num_iterations"], cfg["max_steps"]), (4, 1, 24))
        self.assertEqual((cfg["save_strategy"], cfg["save_steps"]), ("steps", 12))
        self.assertFalse(cfg["save_only_model"] or cfg["save_sharded_ep"] or cfg["use_peft"])
        self.assertEqual(cfg["output_dir"], "/persist/run")
        self.assertEqual(cfg["vllm_server_host"], "trainer-peer")

    def test_rendering_and_rewards(self):
        smoke = yaml.safe_load(SMOKE_RECIPE.read_text())
        cfg = formal_recipe(Path("/persist/run"), "trainer-peer")
        self.assertTrue(cfg["force_chat_template"])
        self.assertEqual(cfg["chat_template"], "jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
        self.assertEqual(
            (cfg["reasoning_effort"], cfg["max_prompt_length"], cfg["max_completion_length"]), ("medium", 2560, 4096)
        )
        self.assertEqual(cfg["rewards"], smoke["rewards"])
        self.assertEqual(
            [(term["source"], term["name"], term["weight"]) for term in cfg["rewards"]],
            [("whitecircle", "security", 1.0), ("whitecircle", "quality", 0.5), ("whitecircle", "repetition", 1.0)],
        )


if __name__ == "__main__":
    unittest.main()
