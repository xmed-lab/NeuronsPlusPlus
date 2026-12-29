"""CPU-only launcher and release checks. Run python -m unittest discover -s tests."""

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from npp_paths import add_switch
from Data_preprocess.HCP_v3.step6_split_dataset import validate_ids


class Launchers(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="npp tests ")
        self.addCleanup(directory.cleanup)
        self.cwd = Path(directory.name).resolve()
        self.env = dict(os.environ, NPP_PYTHON=sys.executable, CUDA_VISIBLE_DEVICES="", MASTER_PORT="29611",
                        NPP_DATA_ROOT=str(self.cwd / "datasets"),
                        NPP_OUTPUT_ROOT=str(self.cwd / "outputs"),
                        NPP_WEIGHTS_ROOT=str(self.cwd / "weights"),
                        NPP_VIDEO_PYTHON=str(self.cwd / "video/bin/python"))

    def launch(self, script, *args, status=0):
        result = subprocess.run([ROOT / script, *args], cwd=self.cwd, env=self.env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stdout if status == 0 else result.stderr

    def test_help_and_legacy_forwarding(self):
        for kind, stages in (("image", "1234567"), ("video", "12345")):
            new, old = f"scripts/run_{kind}.sh", f"run_neuronsv2_{kind}.sh"
            for script in (new, old):
                self.assertIn("usage:", self.launch(script, "--help"))
            for mode in ("base", "enhance"):
                for extra in ([[], ["hcp"]] if kind == "video" else [[]]):
                    argv = (stages, mode, "1", *extra, "--dry-run")
                    preview = self.launch(new, *argv)
                    self.assertEqual(preview, self.launch(old, kind, *argv))
                    self.assertEqual(len(preview.splitlines()), len(stages))
                    for line in preview.splitlines():
                        cmd = shlex.split(line)
                        target = next(arg for arg in cmd if arg.endswith(".py"))
                        self.assertTrue((ROOT / target).is_file())
                        if "accelerate.commands.launch" in cmd:
                            self.assertEqual(cmd[cmd.index("--gpu_ids") + 1], "all")
                            self.assertEqual(cmd[cmd.index("--main_process_port") + 1], "29611")
                        if kind == "video" and cmd[0] == "[4]":
                            self.assertEqual(cmd[1], self.env["NPP_VIDEO_PYTHON"])
                        if target.startswith(("eval/recon_image", "eval/recon_keyframe", "eval/neuroclips")):
                            self.assertEqual(target.endswith("_enhance.py"), mode == "enhance")
        self.assertFalse(list(self.cwd.iterdir()))

    def test_reject_invalid_arguments(self):
        for args in (("0", "base", "1"), ("33", "base", "1"), ("21", "base", "1"),
                     ("3", "base", "3"), ("3", "../escape", "1"),
                     ("7", "base", "1", "--blend-weight", "1.1")):
            self.launch("scripts/run_image.sh", *args, status=2)
        for args in (("6", "base", "1"), ("2", "base", "4"), ("2", "base", "1", "invalid")):
            self.launch("scripts/run_video.sh", *args, status=2)

    def test_preflight_precedes_cuda_and_creates_no_outputs(self):
        for kind, stages in (("image", "1234567"), ("video", "12345")):
            for stage in stages:
                error = self.launch(f"scripts/run_{kind}.sh", stage, "enhance", "1", status=1)
                self.assertIn(f"Stage {stage}: missing input", error)
        self.assertFalse(list(self.cwd.iterdir()))

    def test_shared_initialization_for_other_subjects(self):
        def initial(stages, *options):
            preview = self.launch("scripts/run_image.sh", stages, "enhance", "2", "--dry-run", *options)
            cmd = shlex.split(preview.splitlines()[-1])
            return Path(cmd[cmd.index("--multi_subject_ckpt") + 1])

        self.assertEqual(initial("2").parents[1].name, "subj_1")
        self.assertEqual(initial("12").parents[1].name, "subj_2")
        local = initial("12")
        local.parent.mkdir(parents=True)
        local.touch()
        self.assertEqual(initial("2"), local)
        self.assertEqual(initial("2", "--multi-subject-ckpt", "init.pth"), self.cwd / "init.pth")

    def test_overrides_and_blending(self):
        script = "scripts/run_image.sh"
        cmd = self.launch(script, "37", "base", "1", "--data-root", "new data", "--dry-run")
        self.assertIn(str(self.cwd / "new data" / "NSD"), cmd)
        self.assertIn(str(self.cwd / "weights"), cmd)
        self.assertIn(str(self.cwd / "outputs"), cmd)
        self.assertIn("--blend-weight 0.7", cmd)
        cmd = self.launch(script, "7", "enhance", "1", "--blend-weight", "0.6", "--dry-run")
        self.assertIn("--blend-weight 0.6 --i2i_refine", cmd)


class Inputs(unittest.TestCase):
    def test_boolean_switches(self):
        parser = argparse.ArgumentParser()
        add_switch(parser, "feature")
        self.assertFalse(parser.parse_args([]).feature)
        self.assertTrue(parser.parse_args(["--feature"]).feature)
        self.assertFalse(parser.parse_args(["--feature", "False"]).feature)
        self.assertFalse(parser.parse_args(["--no-feature"]).feature)

    def test_hcp_indices(self):
        validate_ids([2, 0], [1])
        for train, test in [([1, 1], [2]), ([2], [2]), ([-1], [2]), ([0], [3040]), ([], [1])]:
            with self.assertRaises(ValueError):
                validate_ids(train, test)

    def test_documentation_links(self):
        for name in ("README.md", "docs/reproduction.md", "docs/setup.md", "THIRD_PARTY_NOTICES.md"):
            document = ROOT / name
            for link in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
                if "://" in link:
                    continue
                path, _, anchor = link.partition("#")
                target = document.parent / path if path else document
                self.assertTrue(target.exists(), link)
                if anchor:
                    titles = re.findall(r"^#+ (.*)$", target.read_text(encoding="utf-8"), re.M)
                    self.assertIn(anchor, [t.lower().replace(" ", "-") for t in titles])


if __name__ == "__main__":
    unittest.main()
