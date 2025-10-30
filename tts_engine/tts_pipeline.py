from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .processor import TextProcessor
from .fastspeech2_model import FastSpeech2Model
from .tf_vocoder import TFMelGANVocoder
from .hifigan_vocoder import HiFiGANVocoder


class KoreanTTSPipeline:
    def __init__(self, vocoder: str = "kss") -> None:
        print("🚀 Initializing TTS Pipeline...")
        self.processor = TextProcessor()
        self.tts_model = FastSpeech2Model()
        if vocoder.lower() == "hifi":
            self.vocoder = HiFiGANVocoder()
        else:
            self.vocoder = TFMelGANVocoder()
        print("✅ All models loaded successfully!")

    def synthesize(self, text: str, output_path: str | None = None, speed: float = 1.0) -> np.ndarray:
        # Text → mel
        ids = self.processor.text_to_sequence(text)
        mel = self.tts_model.synthesize_mel(ids, speed=speed)
        np.save("mel.npy", mel.astype(np.float32))
        print(f"✅ mel.npy saved: {mel.shape}")
        # Save mel image
        mel_img = mel[0]  # [80, T]
        plt.figure(figsize=(10, 3))
        plt.imshow(mel_img, origin="lower", aspect="auto", interpolation="nearest", cmap="magma")
        plt.colorbar(label="Amplitude")
        plt.tight_layout()
        plt.savefig("generated_mel.png", dpi=150)
        plt.close()
        print("✅ generated_mel.png saved")
        # mel → audio (KSS MB-MelGAN). If output_path is None, vocoder default is used
        if output_path is None:
            audio = self.vocoder.mel_to_audio(mel)
        else:
            audio = self.vocoder.mel_to_audio(mel, output_path=output_path)
        return audio
