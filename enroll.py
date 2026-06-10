#!/usr/bin/env python3
"""
Этап 1: запись голосового профиля пользователя.

Использование:
    python enroll.py Эрик
    python enroll.py Баха

Скрипт записывает NUM_SAMPLES голосовых фраз, извлекает эмбеддинги
через SpeechBrain ECAPA-TDNN и сохраняет усреднённый профиль в profiles/.
"""

import sys
import os
import time
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
from pathlib import Path

SAMPLE_RATE = 16000
DURATION = 4       # секунды на одну запись
NUM_SAMPLES = 5    # сколько фраз записываем
PROFILES_DIR = Path("profiles")

PHRASES = [
    "Калитка, открой",
    "Добрый день, открой пожалуйста",
    "Это я, открой",
    "Открой калитку",
    "Калитка открыта",
]


def record_clip(prompt: str) -> np.ndarray:
    print(f"\n  {prompt}")
    print(f"  Говорите в течение {DURATION} секунд... ", end="", flush=True)
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    print("готово.")
    return audio.squeeze()


def load_model():
    from speechbrain.pretrained import EncoderClassifier
    print("Загружаю модель ECAPA-TDNN (первый раз скачает ~200 МБ)...")
    model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb",
        run_opts={"device": "cpu"},
    )
    return model


def extract_embedding(model, audio: np.ndarray) -> np.ndarray:
    import torch
    tensor = torch.tensor(audio).unsqueeze(0)
    with torch.no_grad():
        embedding = model.encode_batch(tensor)
    return embedding.squeeze().numpy()


def main():
    if len(sys.argv) < 2:
        print("Использование: python enroll.py <Имя>")
        sys.exit(1)

    name = sys.argv[1]
    PROFILES_DIR.mkdir(exist_ok=True)

    profile_path = PROFILES_DIR / f"{name}.npy"
    if profile_path.exists():
        print(f"Профиль '{name}' уже существует. Перезаписать? [y/N]: ", end="")
        if input().strip().lower() != "y":
            print("Отмена.")
            sys.exit(0)

    model = load_model()

    print(f"\nЗаписываю профиль для: {name}")
    print(f"Прочитайте вслух {NUM_SAMPLES} фраз по команде.\n")

    embeddings = []
    tmp_wav = PROFILES_DIR / "_tmp.wav"

    for i, phrase in enumerate(PHRASES[:NUM_SAMPLES]):
        audio = record_clip(f"Фраза {i+1}/{NUM_SAMPLES}: «{phrase}»")

        # Сохраняем временный WAV для передачи в модель
        wav.write(str(tmp_wav), SAMPLE_RATE, (audio * 32767).astype(np.int16))

        emb = extract_embedding(model, audio)
        embeddings.append(emb)
        print(f"  Эмбеддинг {i+1} получен, норма: {np.linalg.norm(emb):.3f}")

    tmp_wav.unlink(missing_ok=True)

    # Усредняем и нормируем — косинусное сходство будет просто скалярным произведением
    mean_emb = np.mean(embeddings, axis=0)
    mean_emb /= np.linalg.norm(mean_emb)

    np.save(profile_path, mean_emb)
    print(f"\nПрофиль сохранён: {profile_path}")
    print(f"Форма эмбеддинга: {mean_emb.shape}")


if __name__ == "__main__":
    main()
