from __future__ import annotations

from typing import List
import numpy as np
import os


def _lazy_import_tf_model():
    from tensorflow_tts.inference import TFAutoModel  # type: ignore
    import tensorflow as tf  # type: ignore
    # Prefer CPU to avoid missing GPU kernels on macOS Metal
    try:
        tf.config.set_visible_devices([], 'GPU')
    except Exception:
        pass
    return TFAutoModel, tf


class FastSpeech2Model:
    def __init__(self, model_name: str = "tensorspeech/tts-fastspeech2-kss-ko", cache_dir: str = "./model_cache") -> None:
        # Ensure HF endpoint is valid to avoid Invalid URL '/api/...' errors
        if not os.getenv("HF_ENDPOINT") and not os.getenv("HF_HUB_BASE_URL"):
            os.environ["HF_ENDPOINT"] = "https://huggingface.co"
        # Also disable Metal backend via env for safety
        os.environ.setdefault("TF_METAL_ENABLE", "0")
        TFAutoModel, _ = _lazy_import_tf_model()
        # Use standard remote loading; HF cache handles storage
        self.model = TFAutoModel.from_pretrained(model_name)

    def synthesize_mel(self, input_ids: List[int], speed: float = 1.0) -> np.ndarray:
        TFAutoModel, tf = _lazy_import_tf_model()
        input_tensor = tf.expand_dims(tf.convert_to_tensor(input_ids, dtype=tf.int32), 0)
        mel_before, mel_after, *_ = self.model.inference(
            input_ids=input_tensor,
            speaker_ids=tf.convert_to_tensor([0], dtype=tf.int32),
            speed_ratios=tf.convert_to_tensor([speed], dtype=tf.float32),
            f0_ratios=tf.convert_to_tensor([1.0], dtype=tf.float32),
            energy_ratios=tf.convert_to_tensor([1.0], dtype=tf.float32),
        )
        mel = mel_after.numpy().transpose(0, 2, 1)  # [1, 80, T]
        return mel
