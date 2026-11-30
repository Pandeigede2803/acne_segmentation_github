"""Tests for the v2 manifest bootstrap helper."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.bootstrap_v2_manifest import build_base_manifest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "bootstrap_v2_manifest.py"


def write_layout(root: Path) -> dict:
    annotations = root / "annotations.json"
    annotations.write_text(json.dumps({"images": [
        {"file_name": "levle0_1.jpg"}, {"file_name": "levle3_2.jpg"},
    ]}), encoding="utf-8")
    classification = root / "Classification"
    classification.mkdir()
    (classification / "NNEW_trainval_0.txt").write_text(
        "levle0_1.jpg 0 3\n", encoding="utf-8")
    (classification / "NNEW_test_0.txt").write_text(
        "levle3_2.jpg 3 55\n", encoding="utf-8")
    images = root / "images"
    images.mkdir()
    (images / "levle0_1.jpg").write_bytes(b"fake-image")
    (images / "levle3_2.jpg").write_bytes(b"fake-image")
    scripts = root / "scripts"
    scripts.mkdir()
    refine = scripts / "refine_masks_color_v2.py"
    refine.write_text(
        "import argparse\n"
        "from pathlib import Path\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--output-dir', type=Path)\n"
        "for name in ('--image-dir','--annotations','--manifest','--levels','--sigma','--morph-kernel','--min-candidate-ratio','--annulus-radius-factor','--min-valid-pixels','--grid-samples'):\n"
        "    p.add_argument(name)\n"
        "p.add_argument('--per-level')\n"
        "p.add_argument('--no-overlays', action='store_true')\n"
        "p.add_argument('--max-images', type=int, default=0)\n"
        "a=p.parse_args()\n"
        "a.output_dir.mkdir(parents=True, exist_ok=True)\n"
        "(a.output_dir/'refined_manifest_v2.csv').write_text('filename\\n')\n",
        encoding="utf-8")
    return {"annotations": annotations, "classification": classification,
            "images": images, "scripts": scripts, "output": root / "out"}


class BootstrapTests(unittest.TestCase):
    def test_build_base_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = write_layout(Path(tmp))
            rows = build_base_manifest(layout["annotations"], layout["classification"], 0)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["label_name"], "levle0")
        self.assertEqual(rows[0]["split"], "train")
        self.assertEqual(rows[1]["label_name"], "levle3")

    def test_dry_run_does_not_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = write_layout(Path(tmp))
            command = [sys.executable, str(SCRIPT),
                       "--scripts-dir", str(layout["scripts"]),
                       "--image-dir", str(layout["images"]),
                       "--annotations", str(layout["annotations"]),
                       "--classification-dir", str(layout["classification"]),
                       "--output-dir", str(layout["output"])]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("DRY-RUN", result.stdout)
            self.assertFalse(layout["output"].exists())

    def test_execute_with_fake_refine(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = write_layout(Path(tmp))
            command = [sys.executable, str(SCRIPT),
                       "--scripts-dir", str(layout["scripts"]),
                       "--image-dir", str(layout["images"]),
                       "--annotations", str(layout["annotations"]),
                       "--classification-dir", str(layout["classification"]),
                       "--output-dir", str(layout["output"]), "--execute"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((layout["output"] / "refined_manifest_v2.csv").is_file())
            self.assertFalse(list(layout["output"].parent.glob(".out.base_manifest_*.csv")))


if __name__ == "__main__":
    unittest.main()
