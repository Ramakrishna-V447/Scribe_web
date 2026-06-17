import gc
import time
import torch
import torchaudio
import torchaudio.transforms as T
import librosa
import numpy as np
import whisper
from sklearn.cluster import KMeans

# ==========================================================
# CONFIGURATION & LOAD MODELS
# ==========================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[ML Pipeline] Using device: {device}")

print("[ML Pipeline] Loading Whisper Base...")
whisper_model = whisper.load_model("base")
print("[ML Pipeline] Whisper loaded successfully")

# ==========================================================
# SPEAKER EMBEDDING USING MFCC
# ==========================================================

def get_speaker_embedding(audio_array, start_sec, end_sec, sr=16000):
    try:
        start   = int(start_sec * sr)
        end     = int(end_sec   * sr)
        segment = audio_array[start:end]

        # Skip very short segments
        if len(segment) < 1600:
            return None

        # Convert to tensor
        waveform = torch.tensor(segment).unsqueeze(0).float()

        # Extract MFCC features as speaker embedding
        mfcc_transform = T.MFCC(
            sample_rate=sr,
            n_mfcc=40,
            melkwargs={
                "n_fft":    512,
                "n_mels":   40,
                "hop_length": 160
            }
        )

        mfcc       = mfcc_transform(waveform)            # (1, 40, time)
        embedding  = mfcc.mean(dim=2).squeeze().numpy()  # (40,)

        return embedding

    except Exception:
        return None

# ==========================================================
# TRANSCRIPTION
# ==========================================================

def transcribe_audio(audio_array):
    result = whisper_model.transcribe(
        audio_array.astype(np.float32),
        language="en",
        word_timestamps=True,
        fp16=torch.cuda.is_available()
    )
    return result["segments"]

# ==========================================================
# SPEAKER CLUSTERING
# ==========================================================

def assign_speakers(segments, audio_array, sr=16000):
    embeddings = []
    indexes    = []

    for i, seg in enumerate(segments):
        embedding = get_speaker_embedding(
            audio_array,
            seg["start"],
            seg["end"],
            sr
        )
        if embedding is not None:
            embeddings.append(embedding)
            indexes.append(i)

    if len(embeddings) < 2:
        return {
            i: "Doctor"
            for i in range(len(segments))
        }

    kmeans = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10
    )
    labels = kmeans.fit_predict(np.array(embeddings))

    speaker_map = {}
    results     = {}

    for index, label in zip(indexes, labels):
        if label not in speaker_map:
            speaker_map[label] = (
                "Doctor"
                if len(speaker_map) == 0
                else "Patient"
            )
        results[index] = speaker_map[label]

    return results

# ==========================================================
# FORMAT TRANSCRIPT FOR API
# ==========================================================

def format_transcript(segments, labels):
    output = []
    for i, segment in enumerate(segments):
        speaker   = labels.get(i, "Unknown")
        timestamp = time.strftime(
            "%H:%M:%S",
            time.gmtime(segment["start"])
        )
        text = segment["text"].strip()
        
        output.append({
            "speaker": speaker,
            "timestamp": timestamp,
            "text": text,
            "start": segment["start"],
            "end": segment["end"]
        })

    return output

# ==========================================================
# MAIN PIPELINE FUNCTION
# ==========================================================

def process_audio_file(audio_path):
    """
    Processes the audio file and returns a structured dictionary
    suitable for a JSON API response.
    """
    try:
        print(f"[ML Pipeline] Loading audio from {audio_path}...")
        audio_array, sr = librosa.load(
            audio_path,
            sr=16000,
            mono=True
        )
        duration = len(audio_array) / sr

        print("[ML Pipeline] Transcribing audio...")
        segments = transcribe_audio(audio_array)

        if not segments:
            return {"error": "No speech detected in the audio file."}

        print("[ML Pipeline] Detecting speakers...")
        speaker_labels = assign_speakers(
            segments,
            audio_array,
            sr
        )

        transcript = format_transcript(
            segments,
            speaker_labels
        )

        doctor_count = sum(1 for value in speaker_labels.values() if value == "Doctor")
        patient_count = sum(1 for value in speaker_labels.values() if value == "Patient")

        # Cleanup memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "success": True,
            "summary": {
                "duration_seconds": round(duration, 1),
                "total_segments": len(segments),
                "doctor_segments": doctor_count,
                "patient_segments": patient_count
            },
            "transcript": transcript
        }

    except Exception as error:
        return {"success": False, "error": str(error)}
