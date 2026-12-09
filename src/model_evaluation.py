import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


class TrainingRecord:
    """Loads a teammate's saved history and results and summarises overfitting signals."""

    def __init__(self, name, history_path, results_path=None):
        self.name = name
        self.history = self._read_history(history_path)
        self.results = json.loads(Path(results_path).read_text()) if results_path else {}

    @staticmethod
    def _read_history(path):
        with Path(path).open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        keys = ("accuracy", "val_accuracy", "loss", "val_loss")
        return {k: np.array([float(r[k]) for r in rows]) for k in keys}

    @property
    def epochs(self):
        return np.arange(1, len(self.history["loss"]) + 1)

    def summary(self):
        h = self.history
        best = int(np.argmin(h["val_loss"]))
        return {
            "model": self.name,
            "epochs": len(h["loss"]),
            "best_epoch": best + 1,
            "train_acc_best": h["accuracy"][best],
            "val_acc_best": h["val_accuracy"][best],
            "acc_gap_pp": 100 * (h["accuracy"][best] - h["val_accuracy"][best]),
            "val_loss_best": h["val_loss"][best],
            "val_loss_last": h["val_loss"][-1],
            "val_loss_rise_after_best": h["val_loss"][-1] - h["val_loss"][best],
            "train_loss_last": h["loss"][-1],
            "minutes": self.results.get("training_minutes"),
            "trainable_params": self.results.get("trainable_parameters"),
        }


class TestSetEvaluator:
    """Scores saved Keras models on the untouched test split with one consistent pipeline."""

    def __init__(self, data_dir, image_size=(180, 180), batch_size=32, classes=("cat", "dog")):
        self.classes = list(classes)
        self.dataset = keras.utils.image_dataset_from_directory(
            Path(data_dir) / "test", class_names=self.classes, label_mode="binary",
            image_size=image_size, batch_size=batch_size, shuffle=False)
        self.paths = np.array(self.dataset.file_paths)
        self.labels = np.concatenate([y.numpy().ravel() for _, y in self.dataset]).astype(int)
        self.probabilities = {}
        self.seconds = {}

    def score(self, name, model_path):
        model = keras.models.load_model(model_path, compile=False)
        started = time.perf_counter()
        self.probabilities[name] = model.predict(self.dataset, verbose=0).ravel()
        self.seconds[name] = time.perf_counter() - started
        keras.backend.clear_session()
        return self.metrics(name)

    def add_probabilities(self, name, probabilities):
        self.probabilities[name] = np.asarray(probabilities).ravel()
        return self.metrics(name)

    def metrics(self, name, threshold=0.5):
        p = self.probabilities[name]
        y_hat = (p >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(self.labels, y_hat, labels=[0, 1]).ravel()
        return {
            "model": name,
            "test_accuracy": accuracy_score(self.labels, y_hat),
            "precision_dog": precision_score(self.labels, y_hat, zero_division=0),
            "recall_dog": recall_score(self.labels, y_hat, zero_division=0),
            "f1_dog": f1_score(self.labels, y_hat, zero_division=0),
            "recall_cat": tn / (tn + fp),
            "roc_auc": roc_auc_score(self.labels, p),
            "test_log_loss": log_loss(self.labels, np.clip(p, 1e-7, 1 - 1e-7)),
            "errors": int(fp + fn),
            "cats_called_dog": int(fp),
            "dogs_called_cat": int(fn),
        }

    def table(self):
        return pd.DataFrame([self.metrics(n) for n in self.probabilities]).set_index("model")

    def confusion(self, name):
        y_hat = (self.probabilities[name] >= 0.5).astype(int)
        return confusion_matrix(self.labels, y_hat, labels=[0, 1])

    def roc(self, name):
        fpr, tpr, _ = roc_curve(self.labels, self.probabilities[name])
        return fpr, tpr

    def mistakes(self, name, per_class=4):
        p = self.probabilities[name]
        picked = []
        for label in (0, 1):
            wrong = np.where(((p >= 0.5).astype(int) != self.labels) & (self.labels == label))[0]
            picked.extend(wrong[np.argsort(-np.abs(p[wrong] - 0.5))][:per_class])
        return [(self.paths[i], self.classes[self.labels[i]], float(p[i])) for i in picked]

    def shared_mistakes(self, names):
        sets = [set(np.where((self.probabilities[n] >= 0.5).astype(int) != self.labels)[0]) for n in names]
        return sorted(set.intersection(*sets))


class BackboneComparison:
    """Frozen-backbone bonus: same pooled head, same split, cached features, different ImageNet backbones."""

    BACKBONES = {
        "VGG16": (keras.applications.VGG16, keras.applications.vgg16.preprocess_input),
        "ResNet50": (keras.applications.ResNet50, keras.applications.resnet50.preprocess_input),
    }

    def __init__(self, data_dir, image_size=(180, 180), batch_size=32, seed=42, classes=("cat", "dog")):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.batch_size = batch_size
        self.seed = seed
        self.classes = list(classes)
        self.features = {}
        self.histories = {}
        self.models = {}

    def _split(self, split):
        return keras.utils.image_dataset_from_directory(
            self.data_dir / split, class_names=self.classes, label_mode="binary",
            image_size=self.image_size, batch_size=self.batch_size, shuffle=False)

    def extract(self, backbone):
        builder, preprocess = self.BACKBONES[backbone]
        base = builder(weights="imagenet", include_top=False, pooling="avg", input_shape=(*self.image_size, 3))
        base.trainable = False
        started = time.perf_counter()
        out = {}
        for split in ("train", "validation", "test"):
            xs, ys = [], []
            for images, labels in self._split(split):
                xs.append(base(preprocess(images), training=False).numpy())
                ys.append(labels.numpy().ravel())
            out[split] = (np.concatenate(xs), np.concatenate(ys))
        self.features[backbone] = out
        keras.backend.clear_session()
        return out["train"][0].shape[1:], time.perf_counter() - started

    def train_head(self, backbone, epochs=20):
        keras.utils.set_random_seed(self.seed)
        train, val = self.features[backbone]["train"], self.features[backbone]["validation"]
        inputs = keras.Input(shape=train[0].shape[1:])
        x = keras.layers.Dense(256, activation="relu")(inputs)
        x = keras.layers.Dropout(0.5)(x)
        outputs = keras.layers.Dense(1, activation="sigmoid")(x)
        model = keras.Model(inputs, outputs, name=f"{backbone.lower()}_frozen_head")
        model.compile(optimizer=keras.optimizers.RMSprop(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
        stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=epochs, restore_best_weights=True)
        history = model.fit(*train, validation_data=val, epochs=epochs, batch_size=self.batch_size,
                            callbacks=[stop], verbose=0).history
        self.histories[backbone] = {k: np.array(v) for k, v in history.items()}
        self.models[backbone] = model
        return model

    def test_probabilities(self, backbone):
        x, _ = self.features[backbone]["test"]
        return self.models[backbone].predict(x, verbose=0).ravel()

    def summary(self, backbone):
        h = self.histories[backbone]
        best = int(np.argmin(h["val_loss"]))
        return {
            "backbone": backbone,
            "feature_shape": "×".join(map(str, self.features[backbone]["train"][0].shape[1:])),
            "head_params": self.models[backbone].count_params(),
            "best_epoch": best + 1,
            "train_acc_best": h["accuracy"][best],
            "val_acc_best": h["val_accuracy"][best],
            "acc_gap_pp": 100 * (h["accuracy"][best] - h["val_accuracy"][best]),
            "val_loss_best": h["val_loss"][best],
        }
