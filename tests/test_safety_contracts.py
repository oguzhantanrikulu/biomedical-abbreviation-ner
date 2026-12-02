import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from biomed_ner.features import featurize_sentence
from biomed_ner.inference import demo_features
from biomed_ner.run_paths import resolve_output_root


class RunIsolationTests(unittest.TestCase):
    def test_default_smoke_and_full_are_unique_and_outside_reference(self):
        smoke = resolve_output_root(["--smoke-test"], {})
        full = resolve_output_root([], {})
        self.assertEqual(smoke.parent, ROOT / "runs")
        self.assertNotEqual(smoke, full)
        self.assertTrue(smoke.name.startswith("smoke-"))
        self.assertFalse(smoke.exists())

    def test_explicit_path_and_child_environment_agree(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = resolve_output_root(["--output-root", temp], {})
            child = resolve_output_root([], {"BIOMED_NER_OUTPUT_ROOT": str(parent)})
            self.assertEqual(parent, child)

    def test_reference_root_rejected(self):
        for path in (ROOT, ROOT / "results", ROOT / "docs"):
            with self.assertRaises(ValueError):
                resolve_output_root(["--output-root", str(path)], {})

    def test_classical_dry_run_has_no_neural_training_or_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "not-created"
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/run_all.py"), "--smoke-test",
                 "--classical-only", "--dry-run", "--output-root", str(destination)],
                check=True, capture_output=True, text=True,
            )
            plan = json.loads(result.stdout)
            names = [step["name"] for step in plan["commands"]]
            self.assertIn("error_analysis", names)
            self.assertNotIn("architecture_experiment", names)
            self.assertFalse(any("transformer" in name for name in names))
            self.assertFalse(destination.exists())

    def test_pipeline_passes_same_destination_and_current_predictions_to_children(self):
        spec = importlib.util.spec_from_file_location("pipeline", ROOT / "scripts/run_all.py")
        pipeline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pipeline)
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp)
            calls = []
            def run(command, **kwargs):
                calls.append((command, kwargs))
                if command[1].endswith("run_crf_experiment.py"):
                    predictions = destination / "results/predictions"
                    predictions.mkdir(parents=True)
                    (predictions / "current.csv").write_text("token,label\n")
            with patch.object(pipeline, "OUTPUT_ROOT", destination), \
                 patch.object(pipeline, "PREDICTIONS_DIR", destination / "results/predictions"), \
                 patch.object(pipeline.subprocess, "run", side_effect=run), \
                 patch.object(sys, "argv", ["run_all.py", "--classical-only", "--smoke-test"]):
                pipeline.main()
            self.assertEqual(len(calls), 6)
            self.assertTrue(all(c[1]["env"]["BIOMED_NER_OUTPUT_ROOT"] == temp for c in calls))
            error = next(c[0] for c in calls if c[0][1].endswith("run_error_analysis.py"))
            self.assertIn(str(destination / "results/predictions/current.csv"), error)


class FeatureContractTests(unittest.TestCase):
    def test_demo_matches_supplied_pos_feature_contract(self):
        tokens, features = demo_features("tumour necrosis factor TNF", "NN NN NN NNP")
        self.assertEqual(features, featurize_sentence(tokens, ["NN", "NN", "NN", "NNP"], "rich"))
        self.assertEqual(features[-1]["pos"], "NNP")

    def test_demo_refuses_missing_or_misaligned_pos(self):
        for text, pos in [("TNF rises", ""), ("TNF rises", "NNP"), ("", "")]:
            with self.assertRaises(ValueError):
                demo_features(text, pos)

    def test_unknown_feature_mode_is_not_silently_basic(self):
        with self.assertRaises(ValueError):
            featurize_sentence(["TNF"], ["NNP"], "rihc")


class MetricContractTests(unittest.TestCase):
    def test_partial_long_form_is_not_a_correct_entity(self):
        from biomed_ner.metrics import compute_entity_metrics, compute_token_metrics
        truth = [["B-LF", "I-LF", "O"]]
        predicted = [["B-LF", "O", "O"]]
        self.assertEqual(compute_entity_metrics(truth, predicted)["micro_f1"], 0)
        self.assertGreater(compute_token_metrics(truth, predicted)["weighted_f1"], 0)


if __name__ == "__main__":
    unittest.main()
