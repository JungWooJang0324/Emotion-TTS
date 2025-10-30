from __future__ import annotations

from tts_engine.tts_pipeline import KoreanTTSPipeline
import sys


def main() -> None:
    # Usage: python app.py [hifi]
    vocoder = "hss"
    if len(sys.argv) > 1 and sys.argv[1].lower() == "hifi":
        vocoder = "hifi"
    else:
        vocoder = "kss"
    pipeline = KoreanTTSPipeline(vocoder=vocoder)
    text = "TTS는 'Text to Speech'의 약자로, 텍스트를 음성으로 변환해주는 기술(음성합성)입니다. 텍스트를 입력하면 컴퓨터가 이를 인식하여 사람의 목소리처럼 자연스러운 음성으로 출력해주는 서비스로, AI 스피커, 내비게이션, 오디오북 등 다양한 분야에 활용됩니다."
    # Let pipeline/vocoder decide filename: output_kss.wav (TF MB-MelGAN) or output_hifi.wav (HiFi-GAN)
    pipeline.synthesize(text)


if __name__ == "__main__":
    main()
