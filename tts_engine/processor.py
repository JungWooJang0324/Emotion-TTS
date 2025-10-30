from __future__ import annotations

from typing import List
import os


def _lazy_import_processor():
    from tensorflow_tts.inference import AutoProcessor  # type: ignore
    return AutoProcessor


class TextProcessor:
    def __init__(self, model_name: str = "tensorspeech/tts-fastspeech2-kss-ko", cache_dir: str = "./model_cache") -> None:
        # Ensure HF endpoint is valid to avoid Invalid URL '/api/...' errors
        if not os.getenv("HF_ENDPOINT") and not os.getenv("HF_HUB_BASE_URL"):
            os.environ["HF_ENDPOINT"] = "https://huggingface.co"
        AutoProcessor = _lazy_import_processor()
        # Use standard remote loading; HF cache handles storage
        self.processor = AutoProcessor.from_pretrained(model_name)

    def text_to_sequence(self, text: str) -> List[int]:
        return self.processor.text_to_sequence(text)
