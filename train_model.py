"""Train a small Reservoir Computing (RC) classifier for 1D signals.

This script intentionally mirrors the repo's RC examples:
- `RC_StockPriceRandom`: reservoir + simple readout
- `mnist1d-classification.ipynb`: classify 1D signals (length 40)

Here we implement an ESN-style reservoir using a *fixed* (non-trainable)
SimpleRNN layer (random recurrent weights), and train only a linear readout.

Output artifacts (created under `models/`):
- rc_classifier.keras              (Keras v3 model)
- labels.txt                       (one label per line)

Then run `generate_tflite.py` to produce a `.tflite` and Arduino header.
"""

from __future__ import annotations

import argparse
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
from urllib.request import urlopen

import numpy as np


@dataclass(frozen=True)
class TrainConfig:
	seed: int = 42
	timesteps: int = 40
	feature_dim: int = 1
	num_classes: int = 10
	reservoir_units: int = 64
	spectral_radius: float = 0.9
	input_scale: float = 0.5
	batch_size: int = 64
	epochs: int = 25
	learning_rate: float = 1e-2


def _set_seeds(seed: int) -> None:
	os.environ.setdefault("PYTHONHASHSEED", str(seed))
	np.random.seed(seed)


def _download_mnist1d(out_path: Path) -> None:
	out_path.parent.mkdir(parents=True, exist_ok=True)
	url = "https://github.com/greydanus/mnist1d/raw/master/mnist1d_data.pkl"
	with urlopen(url) as resp:  # nosec - URL is fixed to public dataset
		payload = resp.read()
	out_path.write_bytes(payload)


def load_mnist1d(dataset_path: Path, *, timesteps: int) -> Tuple[np.ndarray, np.ndarray]:
	"""Return (x, y) where x is float32 shape [N, timesteps] and y is int64 shape [N]."""
	if not dataset_path.exists():
		_download_mnist1d(dataset_path)

	with dataset_path.open("rb") as f:
		data = pickle.load(f)

	x = np.asarray(data["x"], dtype=np.float32)
	y = np.asarray(data["y"], dtype=np.int64)
	if x.ndim != 2 or x.shape[1] != timesteps:
		raise ValueError(f"Unexpected MNIST1D x shape {x.shape}; expected [N, {timesteps}]")
	if y.ndim != 1 or y.shape[0] != x.shape[0]:
		raise ValueError(f"Unexpected MNIST1D y shape {y.shape}; expected [N]")

	return x, y


def _standardize_per_dataset(x: np.ndarray) -> Tuple[np.ndarray, float, float]:
	mean = float(np.mean(x))
	std = float(np.std(x) + 1e-7)
	return (x - mean) / std, mean, std


def _train_val_test_split(
	x: np.ndarray, y: np.ndarray, *, seed: int, train: int = 3500, val: int = 750
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
	if x.shape[0] < train + val + 1:
		raise ValueError("Dataset too small for requested split")
	rng = np.random.default_rng(seed)
	idx = np.arange(x.shape[0])
	rng.shuffle(idx)

	x = x[idx]
	y = y[idx]

	x_train, y_train = x[:train], y[:train]
	x_val, y_val = x[train : train + val], y[train : train + val]
	x_test, y_test = x[train + val :], y[train + val :]
	return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def build_fixed_reservoir_model(cfg: TrainConfig):
	"""Build a fixed-reservoir RNN classifier model.

	Notes:
	  - Reservoir (recurrent) weights are randomized once then frozen.
	  - Only the final dense readout is trained.
	  - We use `unroll=True` to keep the graph static for easier TFLite conversion.
	"""
	try:
		import tensorflow as tf
	except ModuleNotFoundError as e:  # pragma: no cover
		raise ModuleNotFoundError(
			"TensorFlow is required to train this RC model. "
			"Install a supported build, e.g. on Python 3.10/3.11: `pip install tensorflow`. "
			"(TensorFlow wheels may not be available for very new Python versions.)"
		) from e

	tf.random.set_seed(cfg.seed)

	inputs = tf.keras.Input(shape=(cfg.timesteps, cfg.feature_dim), name="signal")

	reservoir = tf.keras.layers.SimpleRNN(
		cfg.reservoir_units,
		activation="tanh",
		use_bias=True,
		return_sequences=False,
		unroll=True,
		name="reservoir",
		trainable=False,
	)
	x = reservoir(inputs)
	logits = tf.keras.layers.Dense(cfg.num_classes, name="readout")(x)
	outputs = tf.keras.layers.Softmax(name="probs")(logits)
	model = tf.keras.Model(inputs=inputs, outputs=outputs, name="rc_classifier")

	# Build weights
	model(tf.zeros((1, cfg.timesteps, cfg.feature_dim), dtype=tf.float32))

	# Initialize reservoir weights with explicit spectral radius.
	kernel, recurrent_kernel, bias = reservoir.get_weights()
	rng = np.random.default_rng(cfg.seed)
	kernel = (rng.uniform(-1.0, 1.0, size=kernel.shape).astype(np.float32)) * cfg.input_scale

	w = rng.normal(0.0, 1.0, size=recurrent_kernel.shape).astype(np.float32)
	eigvals = np.linalg.eigvals(w)
	radius = float(np.max(np.abs(eigvals))) + 1e-7
	recurrent_kernel = (w / radius) * cfg.spectral_radius
	bias = np.zeros_like(bias, dtype=np.float32)
	reservoir.set_weights([kernel, recurrent_kernel, bias])

	# Freeze reservoir (defensive)
	reservoir.trainable = False
	return model


def main() -> int:
	parser = argparse.ArgumentParser(description="Train an RC classifier for MNIST1D signals.")
	parser.add_argument("--out-dir", default="models", help="Output directory for saved model and metadata")
	parser.add_argument("--dataset-path", default="data/mnist1d_data.pkl", help="Local path to MNIST1D pickle")
	parser.add_argument("--reservoir-units", type=int, default=64)
	parser.add_argument("--epochs", type=int, default=25)
	parser.add_argument("--seed", type=int, default=42)
	args = parser.parse_args()

	cfg = TrainConfig(seed=args.seed, reservoir_units=args.reservoir_units, epochs=args.epochs)
	_set_seeds(cfg.seed)

	out_dir = Path(args.out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	x, y = load_mnist1d(Path(args.dataset_path), timesteps=cfg.timesteps)
	x, mean, std = _standardize_per_dataset(x)
	(x_train, y_train), (x_val, y_val), (x_test, y_test) = _train_val_test_split(x, y, seed=cfg.seed)

	# Reshape to [N, T, 1]
	x_train = x_train[..., None]
	x_val = x_val[..., None]
	x_test = x_test[..., None]

	try:
		import tensorflow as tf
	except ModuleNotFoundError as e:  # pragma: no cover
		raise ModuleNotFoundError(
			"TensorFlow is required to run training. "
			"Try using Python 3.10/3.11 and installing: `pip install tensorflow`."
		) from e

	model = build_fixed_reservoir_model(cfg)
	model.compile(
		optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
		loss=tf.keras.losses.SparseCategoricalCrossentropy(),
		metrics=["accuracy"],
	)

	# Train only readout
	for layer in model.layers:
		if layer.name == "readout":
			layer.trainable = True
		elif layer.name == "reservoir":
			layer.trainable = False

	model.summary()

	model.fit(
		x_train,
		y_train,
		validation_data=(x_val, y_val),
		batch_size=cfg.batch_size,
		epochs=cfg.epochs,
		verbose=2,
	)

	test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
	print(f"Test accuracy: {test_acc:.4f}  loss: {test_loss:.4f}")

	# Save artifacts
	model_path = out_dir / "rc_classifier.keras"
	model.save(model_path)

	labels_path = out_dir / "labels.txt"
	labels_path.write_text("\n".join(str(i) for i in range(cfg.num_classes)) + "\n", encoding="utf-8")

	norm_path = out_dir / "normalization.txt"
	norm_path.write_text(f"mean={mean}\nstd={std}\n", encoding="utf-8")

	print(f"Saved model: {model_path.resolve()}")
	print(f"Saved labels: {labels_path.resolve()}")
	print(f"Saved normalization: {norm_path.resolve()}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
