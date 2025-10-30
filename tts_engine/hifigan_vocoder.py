from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch


class HiFiGANVocoder:
    def __init__(self, repo_path: str = "./hifi-gan", device: Optional[str] = None) -> None:
        self.repo_path = Path(repo_path).resolve()
        if str(self.repo_path) not in sys.path:
            sys.path.insert(0, str(self.repo_path))

        from env import AttrDict  # type: ignore
        from models import Generator  # type: ignore

        self.device = torch.device(device) if device else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

        config_path = self.repo_path / "config_universal.json"
        model_path = self.repo_path / "pretrained/generator_universal.pth"

        with open(config_path) as f:
            h = AttrDict(json.load(f))

        self.model = Generator(h).to(self.device)
        state_dict_g = torch.load(model_path.as_posix(), map_location=self.device)
        self.model.load_state_dict(state_dict_g["generator"])  # type: ignore[index]
        self.model.eval()
        try:
            self.model.remove_weight_norm()  # type: ignore[attr-defined]
        except Exception:
            pass

    def mel_to_audio(self, mel: np.ndarray, output_path: str = "output_hifi.wav", sr: int = 22050) -> np.ndarray:
        # mel expected shape: [1, 80, T]
        if mel.ndim != 3 or mel.shape[0] != 1 or mel.shape[1] != 80:
            raise ValueError(f"Unexpected mel shape {mel.shape}; expected [1, 80, T]")

        mel_tensor = torch.from_numpy(mel).float().to(self.device)
        with torch.no_grad():
            y_hat = self.model(mel_tensor)
        audio = y_hat.squeeze().cpu().numpy()
        sf.write(output_path, audio, sr)
        print(f"✅ Audio saved: {output_path}")
        return audio
