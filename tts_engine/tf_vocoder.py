from __future__ import annotations

import os
from typing import Optional

import numpy as np
import soundfile as sf


def _lazy_import_tf_vocoder():
	from tensorflow_tts.inference import TFAutoModel  # type: ignore
	import tensorflow as tf  # type: ignore
	# prefer CPU to avoid missing GPU kernels
	try:
		tf.config.set_visible_devices([], 'GPU')
	except Exception:
		pass
	os.environ.setdefault("TF_METAL_ENABLE", "0")
	return TFAutoModel, tf


class TFMelGANVocoder:
	def __init__(self, model_name: str = "tensorspeech/tts-mb_melgan-kss-ko") -> None:
		# Ensure HF endpoint
		if not os.getenv("HF_ENDPOINT") and not os.getenv("HF_HUB_BASE_URL"):
			os.environ["HF_ENDPOINT"] = "https://huggingface.co"
		TFAutoModel, _ = _lazy_import_tf_vocoder()
		self.model = TFAutoModel.from_pretrained(model_name)

	def mel_to_audio(self, mel: np.ndarray, output_path: str = "output_kss.wav", sr: int = 22050) -> np.ndarray:
		# mel expected [1,80,T]; convert to [1,T,80] for TF vocoder
		if mel.ndim != 3 or mel.shape[0] != 1 or mel.shape[1] != 80:
			raise ValueError(f"Unexpected mel shape {mel.shape}; expected [1, 80, T]")
		_, _, T = mel.shape
		TFAutoModel, tf = _lazy_import_tf_vocoder()
		mel_tf = tf.convert_to_tensor(mel.transpose(0, 2, 1), dtype=tf.float32)  # [1,T,80]
		wav = self.model.inference(mels=mel_tf)
		# Expected shape [1, samples] or [1, samples, 1]
		wav_np = wav.numpy()
		wav_np = np.squeeze(wav_np)
		sf.write(output_path, wav_np, sr)
		print(f"✅ Audio saved: {output_path}")
		return wav_np
