# Emotion-TTS

감정 기반 텍스트-음성 합성(Text-to-Speech) 프로젝트입니다. 
한국어 FastSpeech2(KSS) → Mel, KSS용 MB‑MelGAN(TensorFlow) → Waveform 파이프라인을 기본으로 제공합니다. HiFi‑GAN(참고용)도 함께 보관되어 있습니다.

## 📁 프로젝트 구조

```
Emotion-TTS/
├── app.py                        # 실행 엔트리포인트 (텍스트→멜→오디오)
├── tts_engine/
│   ├── __init__.py
│   ├── processor.py              # AutoProcessor (KSS)
│   ├── fastspeech2_model.py      # FastSpeech2(KSS) → Mel [1,80,T]
│   ├── tf_vocoder.py             # MB‑MelGAN(KSS) → Waveform (기본)
│   ├── hifigan_vocoder.py        # HiFi‑GAN vocoder (옵션)
│   └── tts_pipeline.py           # 전체 파이프라인
├── hifi-gan/                     # 참고용(보관). universal vocoder
├── output.wav                    # 예시 출력
└── README.md
```

## 🚀 빠른 시작

### 1. macOS Apple Silicon(arm64) 권장 환경 (.venv_arm)

TensorFlow는 CPU/Metal 커널 차이와 아키텍처에 민감합니다. macOS ARM에서는 arm64 파이썬 가상환경을 사용하세요.

```bash
cd Emotion-TTS

# arm64 venv 생성/활성화
arch -arm64 /usr/bin/python3 -m venv .venv_arm
source .venv_arm/bin/activate
python -c "import platform, struct; print(platform.machine(), struct.calcsize('P')*8)"  # arm64 64 확인

# 필수 패키지
pip install --upgrade pip wheel
pip install "numpy<2" "scipy<1.11" "librosa==0.9.2" "jamo==0.4.1"
pip install tensorflow-macos==2.15.0 tensorflow-metal==1.1.0
pip install --no-deps TensorFlowTTS
pip install pyyaml inflect click g2p-en g2pM pypinyin unidecode textgrid tqdm h5py matplotlib pyworld
pip install "huggingface-hub==0.14.1" "requests>=2.31" "tensorflow-addons==0.23.0"
```

문제 해결 팁
- AVX/CPU 크래시: x86_64 파이썬이 아닌지 확인(반드시 arm64) 후 재설치
- Metal 커널 미지원 오류: CPU 강제 실행 환경변수 설정 `export TF_METAL_ENABLE=0` `export CUDA_VISIBLE_DEVICES=-1`

참고
- 위의 `tensorflow-macos==2.15.0` 및 `tensorflow-metal==1.1.0`은 “macOS + Apple Silicon(arm64)” 환경에 한정된 권장 조합입니다.
- Intel macOS, Windows, Linux 등 다른 플랫폼에서는 해당 두 패키지를 설치하지 말고, 각자 플랫폼에 맞는 TensorFlow를 사용하세요(예: CPU 전용 tensorflow, 또는 CUDA 호환 tensorflow-cpu/tensorflow).
- 이 프로젝트는 기본적으로 CPU에서도 동작합니다. GPU가 없거나 설정이 어려우면 CPU로 실행하세요.

### 2. 실행 (텍스트→멜→오디오)

```bash
source .venv_arm/bin/activate
python app.py

# hifi로 실행시
python app.py hifi

```

기본 설정
- FastSpeech2(KSS)로 mel 생성, MB‑MelGAN(KSS)로 복원 → `output.wav`
- HiFi‑GAN으로 실험하려면 `tts_engine/tts_pipeline.py`에서 보코더를 `HiFiGANVocoder()`로 바꾸세요.

## 📋 주요 기능

### 🎯 현재 기본 파이프라인 구성
- `processor.py`: `AutoProcessor.from_pretrained("tensorspeech/tts-fastspeech2-kss-ko")`
- `fastspeech2_model.py`: `TFAutoModel.from_pretrained("tensorspeech/tts-fastspeech2-kss-ko")`
- `tf_vocoder.py`: `TFAutoModel.from_pretrained("tensorspeech/tts-mb_melgan-kss-ko")`

### 📊 데이터 로더 (`dataset_loader.py`)
- **`EmotionSpeechDataset`**: AIHub/KEMDy 데이터셋 로드
- CSV 형식: `file`, `text`, `emotion` 컬럼 필요

### 🧠 감정 모델 (`models_emotion.py`)
- **`EmotionClassifier`**: Mel-spectrogram에서 감정 분류
- **`EmotionEncoder`**: TTS에서 감정 조건부 생성

## 📝 사용 예시

### 기본 사용법

```python
from utils_audio import plot_mel, wav_to_mel
from dataset_loader import EmotionSpeechDataset
from models_emotion import EmotionClassifier

# 1. 데이터셋 로드
dataset = EmotionSpeechDataset("path/to/data", "metadata.csv")

# 2. 오디오 처리
import librosa
wav, sr = librosa.load("audio.wav", sr=22050)
mel = wav_to_mel(wav)
plot_mel(mel)

# 3. 감정 분류
classifier = EmotionClassifier()
emotion_logits = classifier(torch.tensor(mel).unsqueeze(0))
```

### 노트북 사용법

1. **1_text_to_mel.ipynb**: 텍스트를 입력하여 mel-spectrogram 생성
2. **2_mel_to_waveform.ipynb**: mel-spectrogram을 waveform으로 변환

## 🔧 설정 및 커스터마이징

### 모델 경로 설정
각 노트북에서 모델 경로를 실제 학습된 가중치 경로로 수정하세요:

```python
# 예시: FastSpeech2 모델 로드
model_path = "path/to/your/fastspeech2_model.pth"
model.load_state_dict(torch.load(model_path))
```

### 데이터셋 형식
CSV 파일은 다음 컬럼을 포함해야 합니다:
- `file`: 오디오 파일 경로
- `text`: 텍스트 내용
- `emotion`: 감정 라벨 (예: "happy", "sad", "angry", "neutral")

## 📦 주요 의존성(핵심)

- tensorflow-macos(arm64), tensorflow-metal
- TensorFlowTTS (FastSpeech2, MB‑MelGAN)
- huggingface-hub, requests
- numpy, scipy, librosa, soundfile

## 🐛 문제 해결

### macOS GPU/Metal 관련
- 일부 TF Op가 Metal에 없을 수 있어 노이즈/에러가 발생합니다. 기본 코드에서 CPU로 강제 실행하도록 설정되어 있습니다.
- 필요 시 환경변수로 제어: `TF_METAL_ENABLE=0`, `CUDA_VISIBLE_DEVICES=-1`

### TTS 모델 로드 실패
- 인터넷 연결 확인
- 모델명 확인: `tts.list_models()`로 사용 가능한 모델 확인

### 오디오 파일 형식 오류
- librosa가 지원하는 형식 사용 (wav, mp3, flac 등)
- 샘플링 레이트 확인 (기본값: 22050Hz)

## 📚 참고 자료

- [FastSpeech2 Paper](https://arxiv.org/abs/2006.04558)
- [HiFi-GAN Paper](https://arxiv.org/abs/2010.05646)
- [TensorFlowTTS (Hugging Face 모델 카드: KSS)](https://huggingface.co/tensorspeech/tts-fastspeech2-kss-ko)

## 📄 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 `LICENSE` 파일을 참조하세요.

## 📞 문의

프로젝트에 대한 질문이나 제안사항이 있으시면 이슈를 생성해주세요.

---

**Happy Coding! 🎵✨**
