"""Smoke tests for the counting head wiring in the real trainer model."""

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
HAS_TORCH = importlib.util.find_spec("torch") is not None


class CountHeadWiringContractTests(unittest.TestCase):
    def test_trainer_builds_model_with_count_flag(self):
        source = (SCRIPTS / "train_proposal_hybrid_resnet50_malds.py").read_text(encoding="utf-8")
        self.assertIn("model = build_model(args, device)", source)
        self.assertIn('count_head=bool(getattr(args, "count_head", False))', source)


@unittest.skipUnless(HAS_TORCH, "torch tidak terpasang")
class CountHeadSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
        try:
            import torch
            from train_proposal_hybrid_resnet50_malds import build_model
        except Exception as error:  # torchvision/timm tidak lengkap
            raise unittest.SkipTest(f"trainer tidak bisa diimpor: {error}")
        cls.torch = torch
        cls.build_model = staticmethod(build_model)

    def _args(self, count_head: bool):
        return SimpleNamespace(pretrained=False, variant="proposed", count_head=count_head)

    def test_true_path_has_count_pred_and_valid_loss(self):
        torch = self.torch
        device = torch.device("cpu")
        model = self.build_model(self._args(True), device)
        model.train()
        inputs = torch.randn(1, 3, 128, 128)
        outputs = model(inputs)

        self.assertIn("count_pred", outputs)
        self.assertEqual(tuple(outputs["count_pred"].shape), (1,))
        self.assertTrue(torch.isfinite(outputs["count_pred"]).all())

        target = torch.tensor([math.log1p(12.0)])
        loss = torch.nn.functional.smooth_l1_loss(outputs["count_pred"], target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad = model.count_head[0].weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())

    def test_false_path_has_no_count_head(self):
        torch = self.torch
        model = self.build_model(self._args(False), torch.device("cpu"))
        model.eval()
        with torch.no_grad():
            outputs = model(torch.randn(1, 3, 128, 128))
        self.assertNotIn("count_pred", outputs)
        self.assertFalse(hasattr(model, "count_head"))


if __name__ == "__main__":
    unittest.main()
