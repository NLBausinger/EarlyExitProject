import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from utils.experiment_data import Variant, VariantDataset, checked_splits, variants_for
from utils.experiment_state import RunRecords, directory_lock


class ExperimentDataTests(unittest.TestCase):
    def test_variant_metadata_and_canonical_clean(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "Cifar100" / "cifar100Poisson32").mkdir(parents=True)
            variants = variants_for(root, "cifar100", ["all"])
            self.assertEqual([var.name for var in variants], ["official_clean", "cifar100Poisson32"])
            noise = variants[1].metadata()
            self.assertEqual(noise["noise_parameter"], "photon_count")
            self.assertEqual(noise["noise_parameter_value"], 32)
            self.assertAlmostEqual(noise["noise_severity"], 0.125)
            self.assertEqual(variants_for(root, "cifar100", ["clean"])[0], variants[0])

    def test_embedded_label_and_duplicate_validation(self):
        official = SimpleNamespace(targets=[1, 0], class_to_idx={"a": 0, "b": 1})
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "img_00000_label_1.png"
            second = root / "00001.png"
            for path in (first, second):
                Image.new("RGB", (32, 32)).save(path)
            variant = Variant("clean", root)
            images = VariantDataset(variant, official, np.asarray, limit=1)
            self.assertEqual(len(images), 1)
            self.assertEqual(images[0][1:], (1, 0))
            self.assertEqual(images[0][0].shape, (32, 32, 3))
            self.assertEqual(images.identity, VariantDataset(variant, official, np.asarray).identity)
            Image.new("RGB", (32, 32)).save(root / "img_00000.png")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                VariantDataset(variant, official, np.asarray)
            (root / "img_00000.png").unlink()
            first.rename(root / "img_00000_label_0.png")
            with self.assertRaisesRegex(ValueError, "Embedded label"):
                VariantDataset(variant, official, np.asarray)

    def test_saved_splits_have_full_unique_coverage(self):
        self.assertEqual(checked_splits({"train_indices": [2, 0], "validation_indices": [1]}, 3),
                         ([2, 0], [1]))
        with self.assertRaisesRegex(ValueError, "partition"):
            checked_splits({"train_indices": [0, 0], "validation_indices": [1]}, 3)


class ExperimentRecordsTests(unittest.TestCase):
    def test_checkpoint_condition_names_resume_and_export(self):
        manifest = {"specification": {"epoch": 20}}
        row = {"dataset": "cifar10", "variant": "gaussian_noise_1", "noise_type": "gaussian_noise",
               "noise_severity": 1, "strategy": "patience", "strategy_hyperparameters": "{}"}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = RunRecords(root, manifest, named_conditions=True)
            records.commit("cifar10", row["variant"], "ordered", [row], {"labels": np.arange(2)})
            self.assertTrue((root / "gaussian_noise_1.json").is_file())
            arrays = root / "predictions" / "gaussian_noise_1.npz"
            self.assertTrue(arrays.is_file())
            resumed = RunRecords(root, manifest, named_conditions=True)
            self.assertTrue(resumed.completed("cifar10", row["variant"], "ordered"))
            resumed.export_summary()
            with (root / "summary.csv").open(newline="") as stream:
                self.assertEqual([item["variant"] for item in csv.DictReader(stream)], [row["variant"]])
            with self.assertRaises(ValueError):
                resumed.record_paths("cifar10", "../clean")

    def test_variant_commit_resume_and_input_identity(self):
        metadata = {"specification": {"strategy": "confidence"}}
        rows = [{"dataset": "cifar10", "variant": "official_clean", "noise_type": "clean",
                 "noise_severity": 0.0, "strategy": "confidence", "strategy_hyperparameters": "{}"}]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with directory_lock(root):
                records = RunRecords(root, metadata)
                self.assertFalse(records.completed("cifar10", "official_clean", "input-a"))
                records.commit("cifar10", "official_clean", "input-a", rows,
                               {"sample_indices": np.arange(3, dtype=np.int32)})
                records.export_summary()
            resumed = RunRecords(root, metadata)
            self.assertTrue(resumed.completed("cifar10", "official_clean", "input-a"))
            with self.assertRaisesRegex(ValueError, "Input files changed"):
                resumed.completed("cifar10", "official_clean", "input-b")
            with self.assertRaisesRegex(ValueError, "different experiment"):
                RunRecords(root, {"specification": {"strategy": "patience"}})
            with (root / "summary.csv").open(newline="", encoding="utf-8") as stream:
                self.assertEqual(next(csv.DictReader(stream))["variant"], "official_clean")
            _, arrays = resumed.record_paths("cifar10", "official_clean")
            with np.load(arrays, allow_pickle=False) as images:
                np.testing.assert_array_equal(images["sample_indices"], np.arange(3))


class FrozenFeatureCacheTests(unittest.TestCase):
    def test_cached_pooled_inputs_replay_with_different_trained_heads(self):
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        from utils.experiment_eval_cache import evaluation_batches

        class Model(nn.Module):
            exit_ids = ["first"]

            def __init__(self, weight, reject_forward=False):
                super().__init__()
                self.exit_heads = nn.ModuleDict({"first": nn.Module()})
                self.exit_heads["first"].classifier = nn.Linear(2, 2, bias=False)
                self.exit_heads["first"].classifier.weight.data.copy_(torch.tensor(weight))
                self.reject_forward = reject_forward

            def forward_with_features(self, images, *, return_exits):
                if self.reject_forward:
                    raise AssertionError("Backbone inference should be reused.")
                pooled = {"first": images + 1}
                exits = {"first": self.exit_heads["first"].classifier(pooled["first"])}
                return images.flip(dims=(1,)), exits, pooled

        labels = np.array([1, 0, 1], dtype=np.int64)
        dataset = TensorDataset(
            torch.tensor([[1., 3.], [4., 2.], [1., 5.]]),
            torch.tensor(labels),
            torch.arange(len(labels)),
        )
        dataset.identity = "ordered-cifar-inputs"
        dataset.labels = labels
        dataset.variant = Variant("official_clean", None)
        loader = DataLoader(dataset, batch_size=2)
        device = torch.device("cpu")
        with TemporaryDirectory() as temporary:
            options = {"want_features": True, "want_logits": True, "prefetch": True,
                       "cache_root": Path(temporary), "identity": {"frozen_model": "same"}}
            first = list(evaluation_batches(Model([[1., 0.], [0., 1.]]), device, loader,
                                            dataset, **options))
            replay = list(evaluation_batches(Model([[0., 1.], [1., 0.]], True), device,
                                             loader, dataset, **options))
        for original, copied in zip(first, replay):
            np.testing.assert_array_equal(original.ids, copied.ids)
            np.testing.assert_array_equal(original.labels, copied.labels)
            np.testing.assert_array_equal(original.final, copied.final)
            np.testing.assert_array_equal(original.logits[:, :, ::-1], copied.logits)
            np.testing.assert_array_equal(original.features[0], copied.features[0])


if __name__ == "__main__":
    unittest.main()

