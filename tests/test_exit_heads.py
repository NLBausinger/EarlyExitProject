import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import TensorDataset

from models.resnet56 import ARCHITECTURE_SETTINGS, DEFAULT_CONFIG, STAGE_EXIT_IDS, Cutout, ResNet56, load_config
from utils.eval_model import load_model
from utils.train_exit_heads import (
    PackedExitClassifiers,
    cache_exit_inputs,
    compute_cached_epoch,
    initialize_exit_heads,
    make_loader,
)


def checkpoint_for(model, mlp_metadata=False):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": ARCHITECTURE_SETTINGS,
        "dataset": "cifar10",
        "normalization_mean": [0.5, 0.5, 0.5],
        "normalization_std": [0.25, 0.25, 0.25],
        "exit_ids": list(model.exit_ids),
    }
    if mlp_metadata:
        checkpoint.update({
            "exit_head_architecture": model.exit_head_architecture,
            "exit_head_hidden_multiplier": model.exit_head_hidden_multiplier,
        })
    return checkpoint


class ExitHeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_rerun_checkpoint_has_only_two_intermediate_heads(self):
        config = load_config(DEFAULT_CONFIG)
        model = ResNet56(10, exit_ids=config["RESNET_EXIT_LOCATIONS"]).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "backbone.pt"
            torch.save(checkpoint_for(model), path)
            restored, _, _, _ = load_model(path, "cpu")
        self.assertEqual(list(restored.exit_heads), list(STAGE_EXIT_IDS))
        final, exits, features = restored.forward_with_features(torch.rand(2, 3, 32, 32))
        self.assertEqual(list(exits), list(STAGE_EXIT_IDS))
        self.assertEqual([t.shape[1] for t in features.values()], [16, 32])
        self.assertEqual(final.shape, (2, 10))

    def test_rerun_cutout_is_one_shared_eight_pixel_square(self):
        config = load_config(DEFAULT_CONFIG)
        self.assertTrue(config["RESNET_CUTOUT_ENABLED"])
        cutout = Cutout(config["RESNET_CUTOUT_LENGTH"], config["RESNET_CUTOUT_N_HOLES"])
        image = torch.ones(3, 32, 32)
        masked = cutout(image)
        coords = (masked[0] == 0).nonzero()
        self.assertEqual(len(coords), 64)
        self.assertEqual((coords.max(0).values - coords.min(0).values + 1).tolist(), [8, 8])
        self.assertTrue(torch.equal(masked, masked[0].expand_as(masked)))
        self.assertTrue(torch.all(image == 1))

    def test_legacy_forward_and_ordered_pooled_features(self):
        images = torch.rand(2, 3, 32, 32)
        for architecture in ("linear", "mlp"):
            with self.subTest(architecture=architecture), torch.no_grad():
                model = ResNet56(100, exit_head_architecture=architecture).eval()
                final, exits = model(images, return_exits=True)
                same_final, same_exits, features = model.forward_with_features(images)
                feature_final, skipped_exits, feature_only = model.forward_with_features(
                    images, return_exits=False
                )
                self.assertEqual(len(exits), 82)
                self.assertEqual(list(exits), model.exit_ids)
                self.assertEqual(list(features), model.exit_ids)
                self.assertEqual(skipped_exits, {})
                self.assertEqual(final.shape, (2, 100))
                torch.testing.assert_close(model(images), final, rtol=0, atol=0)
                torch.testing.assert_close(same_final, final, rtol=0, atol=0)
                torch.testing.assert_close(feature_final, final, rtol=0, atol=0)
                for exit_id in model.exit_ids:
                    self.assertEqual(exits[exit_id].shape, (2, 100))
                    torch.testing.assert_close(same_exits[exit_id], exits[exit_id], rtol=0, atol=0)
                    torch.testing.assert_close(feature_only[exit_id], features[exit_id], rtol=0, atol=0)
                self.assertEqual(
                    [tensor.shape for tensor in features.values()],
                    [(2, 16)] * 28 + [(2, 32)] * 27 + [(2, 64)] * 27,
                )

    def test_mlp_hidden_shapes_and_unrestricted_logits(self):
        model = ResNet56(10, exit_head_architecture="mlp", exit_head_hidden_multiplier=0.5)
        stem = model.exit_heads["stem"].classifier
        late = model.exit_heads[model.exit_ids[-1]].classifier
        self.assertIsInstance(stem[1], nn.ReLU)
        self.assertEqual(stem[0].out_features, 8)
        self.assertEqual(late[0].out_features, 32)
        self.assertIsInstance(model.final_head.classifier, nn.Linear)
        with torch.no_grad():
            stem[-1].weight.zero_()
            stem[-1].bias.fill_(-1)
            torch.testing.assert_close(stem(torch.ones(2, 16)), -torch.ones(2, 10))

    def test_frozen_backbone_gradients_and_batchnorm(self):
        source_model = ResNet56(10)
        source = checkpoint_for(source_model)
        model = initialize_exit_heads(source_model, source, "mlp", 1.0)
        model.train_exit_heads()
        optimizer = torch.optim.Adam(model.exit_heads.parameters(), lr=0.01)
        saved = model.exit_heads["stem"].classifier[0].weight.detach().clone()
        _, exits = model(torch.rand(2, 3, 32, 32), return_exits=True)
        sum(logits.square().mean() for logits in exits.values()).backward()
        optimizer.step()
        self.assertTrue(model.exit_heads.training)
        self.assertTrue(all(not module.training for module in model.modules()
                            if isinstance(module, nn.BatchNorm2d)))
        self.assertTrue(all(parameter.grad is None for name, parameter in model.named_parameters()
                            if not name.startswith("exit_heads.")))
        for name, tensor in model.state_dict().items():
            if not name.startswith("exit_heads."):
                self.assertTrue(torch.equal(tensor, source["model_state_dict"][name]), name)
        self.assertFalse(torch.equal(model.exit_heads["stem"].classifier[0].weight, saved))

    def test_cached_head_training_matches_individual_classifiers(self):
        images = torch.rand(4, 3, 32, 32)
        labels = torch.arange(4)
        data = TensorDataset(images, labels)
        for architecture in ("linear", "mlp"):
            with self.subTest(architecture=architecture):
                model = ResNet56(10, exit_head_architecture=architecture).eval()
                classifiers = PackedExitClassifiers(model)
                source = make_loader(data, [3, 1, 0], 2, False, 0, 42, False)
                cache = cache_exit_inputs(model, source, "cpu")
                pooled, cached_labels, final_preds = cache.tensors
                with torch.no_grad():
                    original_batches = [model(images[idx]) for idx in ([3, 1], [0])]
                    torch.testing.assert_close(
                        final_preds, torch.cat(original_batches).argmax(dim=1)
                    )
                    self.assert_cached_classifier_matches_model(classifiers, model, pooled)
                self.assertEqual(cached_labels.tolist(), [3, 1, 0])

                first_weight = next(classifiers.parameters())
                original = first_weight.detach().clone()
                optimizer = torch.optim.Adam(classifiers.parameters(), lr=0.01)
                loader = make_loader(cache, None, 2, True, 0, 42, False)
                metrics = compute_cached_epoch(classifiers, loader, "cpu", optimizer)
                self.assertEqual(metrics["samples"], 3)
                self.assertEqual(len(metrics["accuracy"]), 82)
                self.assertFalse(torch.equal(first_weight, original))
                classifiers.copy_to(model)
                with torch.no_grad():
                    self.assert_cached_classifier_matches_model(classifiers, model, pooled)

    def assert_cached_classifier_matches_model(self, classifiers, model, pooled):
        widths = [16] * 28 + [32] * 27 + [64] * 27
        feature_columns = pooled.split(widths, dim=1)
        individual = torch.stack([
            head.classifier(features)
            for head, features in zip(model.exit_heads.values(), feature_columns)
        ])
        torch.testing.assert_close(classifiers(pooled), individual, rtol=1e-5, atol=1e-4)

    def test_strict_checkpoint_load_and_linear_compatibility(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "model.pt")
            for architecture in ("linear", "mlp"):
                with self.subTest(architecture=architecture):
                    multiplier = 1.5 if architecture == "mlp" else 1.0
                    original = ResNet56(
                        10, exit_head_architecture=architecture, exit_head_hidden_multiplier=multiplier
                    )
                    checkpoint = checkpoint_for(original, mlp_metadata=architecture == "mlp")
                    torch.save(checkpoint, path)
                    model, _, _, _ = load_model(path, "cpu")
                    self.assertEqual(model.exit_head_architecture, architecture)
                    self.assertEqual(model.exit_head_hidden_multiplier, multiplier)
                    for name, tensor in original.state_dict().items():
                        self.assertTrue(torch.equal(tensor, model.state_dict()[name]), name)

                    checkpoint["exit_ids"].reverse()
                    torch.save(checkpoint, path)
                    with self.assertRaisesRegex(ValueError, "exit order"):
                        load_model(path, "cpu")

                    checkpoint["exit_ids"].reverse()
                    head_key = next(key for key in checkpoint["model_state_dict"] if key.startswith("exit_heads."))
                    del checkpoint["model_state_dict"][head_key]
                    torch.save(checkpoint, path)
                    with self.assertRaisesRegex(RuntimeError, "Missing key"):
                        load_model(path, "cpu")

    def test_incompatible_heads_cannot_be_silently_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "model.pt")
            checkpoint = checkpoint_for(ResNet56(10, exit_head_architecture="mlp"))
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(RuntimeError, "state_dict"):
                load_model(path, "cpu")

            checkpoint["exit_head_architecture"] = "mlp"
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "hidden multiplier"):
                load_model(path, "cpu")


if __name__ == "__main__":
    unittest.main()
