import os
import librosa
import numpy as np


def get_chunks(file_path, sr=22050, chunk_size=20, step_size=10):
    """
    Loads audio with dynamic offset handling for short clips and extracts overlapping chunks.

    - If total audio duration <= 12.0s, uses offset=0.0 so short clips are never skipped.
    - If audio is shorter than chunk_size, returns the full available audio as a single chunk.
    """
    try:
        if file_path.lower().endswith(".aup"):
            try:
                from backend.audacity_loader import load_audacity_project
            except ImportError:
                from audacity_loader import load_audacity_project
            audio_raw, orig_sr = load_audacity_project(file_path)
            if audio_raw is None:
                return []
            if orig_sr and orig_sr != sr:
                audio_raw = librosa.resample(audio_raw.astype(np.float32), orig_sr=orig_sr, target_sr=sr)
            total_duration = len(audio_raw) / float(sr)
            offset = 0.0 if total_duration <= 12.0 else 10.0
            start_sample = int(offset * sr)
            audio = audio_raw[start_sample:]
        else:
            try:
                total_duration = librosa.get_duration(path=file_path)
            except Exception:
                y_tmp, _ = librosa.load(file_path, sr=sr)
                total_duration = len(y_tmp) / float(sr)

            offset = 0.0 if total_duration <= 12.0 else 10.0
            audio, _ = librosa.load(file_path, sr=sr, offset=offset)

        duration = librosa.get_duration(y=audio, sr=sr)
        print(f"Loaded: {os.path.basename(file_path)} | Total duration: {total_duration:.2f}s | Analyzed (offset={offset}s): {duration:.2f}s")

        if len(audio) == 0:
            return []

        chunk_samples = int(chunk_size * sr)
        step_samples = int(step_size * sr)

        if len(audio) < chunk_samples:
            return [audio]

        chunks = []
        start = 0
        while start + chunk_samples <= len(audio):
            chunks.append(audio[start : start + chunk_samples])
            start += step_samples

        print(f"Successfully created {len(chunks)} chunks.")
        return chunks

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return []
