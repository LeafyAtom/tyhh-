#!/usr/bin/env python3
"""
Этап 1: проверка говорящего по голосу.

Использование:
    python verify.py              # один раз
    python verify.py --loop       # непрерывно, Ctrl+C для выхода

Скрипт записывает фрагмент речи, сравнивает с профилями через косинусное
сходство и выводит: «Привет, Эрик (сходство: 0.87)» или «Неизвестный (0.31)».
"""

import sys
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
from pathlib import Path

SAMPLE_RATE = 16000
DURATION = 4
THRESHOLD = 0.75   # ниже — «неизвестный»; подбирается экспериментально
PROFILES_DIR = Path("profiles")


def record_clip() -> np.ndarray:
    print(f"\nГоворите... ({DURATION} сек)", end=" ", flush=True)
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
    print("Загружаю модель...")
    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb",
        run_opts={"device": "cpu"},
    )


def extract_embedding(model, audio: np.ndarray) -> np.ndarray:
    import torch
    tensor = torch.tensor(audio).unsqueeze(0)
    with torch.no_grad():
        emb = model.encode_batch(tensor).squeeze().numpy()
    emb /= np.linalg.norm(emb)
    return emb


def load_profiles() -> dict[str, np.ndarray]:
    profiles = {}
    for path in PROFILES_DIR.glob("*.npy"):
        profiles[path.stem] = np.load(path)
    return profiles


def identify(embedding: np.ndarray, profiles: dict[str, np.ndarray]) -> tuple[str, float]:
    if not profiles:
        return "неизвестный", 0.0

    scores = {name: float(np.dot(embedding, emb)) for name, emb in profiles.items()}
    best_name = max(scores, key=scores.__getitem__)
    best_score = scores[best_name]

    if best_score < THRESHOLD:
        return "неизвестный", best_score
    return best_name, best_score


def run_once(model, profiles: dict[str, np.ndarray]):
    audio = record_clip()
    emb = extract_embedding(model, audio)
    name, score = identify(emb, profiles)

    if name == "неизвестный":
        print(f"  Неизвестный голос (сходство: {score:.3f})")
        print("  [ЗАМОК ЗАКРЫТ]")
    else:
        print(f"  Привет, {name}! (сходство: {score:.3f})")
        print("  [ЗАМОК ОТКРЫТ — в реальной системе сигнал на реле]")

    # Все оценки для отладки
    all_profiles = load_profiles()
    all_scores = {n: float(np.dot(emb, e)) for n, e in all_profiles.items()}
    if len(all_scores) > 1:
        print("  Все оценки:", {n: f"{s:.3f}" for n, s in sorted(all_scores.items(), key=lambda x: -x[1])})


def main():
    loop_mode = "--loop" in sys.argv

    if not PROFILES_DIR.exists() or not list(PROFILES_DIR.glob("*.npy")):
        print("Нет сохранённых профилей. Сначала запустите: python enroll.py <Имя>")
        sys.exit(1)

    profiles = load_profiles()
    print(f"Загружены профили: {list(profiles.keys())}")
    print(f"Порог распознавания: {THRESHOLD}")

    model = load_model()

    if loop_mode:
        print("\nРежим непрерывной проверки (Ctrl+C для выхода)\n")
        try:
            while True:
                run_once(model, profiles)
        except KeyboardInterrupt:
            print("\nВыход.")
    else:
        run_once(model, profiles)


if __name__ == "__main__":
    main()
