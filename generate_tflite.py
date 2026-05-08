"""Convert the trained RC classifier to TensorFlow Lite.

Usage:
  python generate_tflite.py --model models/rc_classifier.keras

Outputs:
  - models/rc_classifier.tflite
  - run_speech_recognition/model_data.h  (C array for Arduino/TFLite Micro)
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _bytes_to_c_array(data: bytes, var_name: str) -> str:
	# 12 bytes per line keeps the Arduino IDE reasonably snappy.
	hex_bytes = [f"0x{b:02x}" for b in data]
	lines = []
	for i in range(0, len(hex_bytes), 12):
		lines.append(", ".join(hex_bytes[i : i + 12]))
	body = ",\n  ".join(lines)
	return (
		f"alignas(16) const unsigned char {var_name}[] = {{\n  {body}\n}};\n"
		f"const unsigned int {var_name}_len = {len(data)};\n"
	)


def write_model_header(tflite_path: Path, header_path: Path, *, var_name: str = "g_rc_model") -> None:
	data = tflite_path.read_bytes()
	header_path.parent.mkdir(parents=True, exist_ok=True)
	guard = header_path.name.replace(".", "_").upper()
	# Don't redefine the C++11 `alignas` keyword. Provide our own macro instead.
	header = [
		f"#ifndef {guard}",
		f"#define {guard}",
		"",
		"#include <cstdint>",
		"#include <cstddef>",
		"",
		"#if defined(__GNUC__)",
		"#define RC_ALIGNAS(x) __attribute__((aligned(x)))",
		"#else",
		"#define RC_ALIGNAS(x)",
		"#endif",
		"",
		_bytes_to_c_array(data, var_name).replace("alignas(16)", "RC_ALIGNAS(16)").rstrip(),
		"",
		f"#endif  // {guard}",
		"",
	]
	header_path.write_text("\n".join(header), encoding="utf-8")


def main() -> int:
	parser = argparse.ArgumentParser(description="Convert trained RC classifier to TFLite + Arduino header")
	parser.add_argument("--model", default="models/rc_classifier.keras", help="Path to saved Keras model")
	parser.add_argument("--out", default="models/rc_classifier.tflite", help="Output .tflite path")
	parser.add_argument(
		"--header",
		default="run_speech_recognition/model_data.h",
		help="Output C header path for Arduino/TFLite Micro",
	)
	args = parser.parse_args()

	model_path = Path(args.model)
	out_path = Path(args.out)
	header_path = Path(args.header)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	try:
		import tensorflow as tf
	except ModuleNotFoundError as e:  # pragma: no cover
		raise ModuleNotFoundError(
			"TensorFlow is required to convert the model to TFLite. "
			"Install a supported build (usually Python 3.10/3.11): `pip install tensorflow`."
		) from e

	model = tf.keras.models.load_model(model_path)

	converter = tf.lite.TFLiteConverter.from_keras_model(model)
	# Keep it conservative for TFLite Micro compatibility.
	converter.optimizations = []
	tflite_model = converter.convert()
	out_path.write_bytes(tflite_model)
	print(f"Wrote TFLite model: {out_path.resolve()} ({len(tflite_model)} bytes)")

	write_model_header(out_path, header_path, var_name="g_rc_model")
	print(f"Wrote Arduino header: {header_path.resolve()}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
