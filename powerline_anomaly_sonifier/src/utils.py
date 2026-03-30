import io
import pandas as pd
import numpy as np
import wave


def anomaly_to_sound_params(anomaly_score: float) -> dict:
    """Map an anomaly score to sonification parameters."""
    norm = np.clip(-anomaly_score, 0, 1)
    return {
        'frequency': 200 + norm * 800,
        'amplitude': 0.1 + norm * 0.9,
        'duration': 0.1 + norm * 0.4,
    }


def _apply_envelope(wave_data: np.ndarray, sample_rate: int, attack: float = 0.02, release: float = 0.05) -> np.ndarray:
    """Apply attack/release envelope to avoid clicks."""
    n = len(wave_data)
    atk = min(int(sample_rate * attack), n // 4)
    rel = min(int(sample_rate * release), n // 4)
    wave_data[:atk] *= np.linspace(0, 1, atk)
    wave_data[-rel:] *= np.linspace(1, 0, rel)
    return wave_data


def _rich_waveform(t: np.ndarray, freq: float, waveform: str = "rich") -> np.ndarray:
    """Generate a rich waveform with harmonics."""
    if waveform == "sine":
        return np.sin(2 * np.pi * freq * t)
    elif waveform == "alarm":
        # Alternating frequency alarm (urgent feel)
        mod = (np.sin(2 * np.pi * 4 * t) > 0).astype(float)
        return np.sin(2 * np.pi * freq * t) * mod + np.sin(2 * np.pi * freq * 1.5 * t) * (1 - mod)
    elif waveform == "pulse":
        # Pulsing beat
        pulse = np.clip(np.sin(2 * np.pi * 3 * t), 0, 1)
        return np.sin(2 * np.pi * freq * t) * pulse
    else:  # "rich" — layered harmonics
        return (
            0.5  * np.sin(2 * np.pi * freq       * t) +
            0.25 * np.sin(2 * np.pi * freq * 2   * t) +
            0.15 * np.sin(2 * np.pi * freq * 3   * t) +
            0.10 * np.sin(2 * np.pi * freq * 0.5 * t)
        )


def generate_tone(frequency: float, amplitude: float, duration: float,
                  sample_rate: int = 44100, waveform: str = "rich") -> bytes:
    """Generate a rich tone and return as WAV bytes."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    wave_data = amplitude * _rich_waveform(t, frequency, waveform)
    wave_data = _apply_envelope(wave_data, sample_rate)
    pcm = np.clip(wave_data * 32767, -32767, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def generate_anomaly_audio(anomaly_scores: np.ndarray, sample_rate: int = 44100,
                           mode: str = "cinematic") -> bytes:
    """
    Generate composite audio from anomaly scores.

    Modes:
      cinematic — scores play as a rising/falling musical phrase with harmonics
      alarm     — urgent pulsing alarm tones, severity-mapped
      heartbeat — rhythmic double-beat, faster for severe anomalies
    """
    segments = []
    silence_short = np.zeros(int(sample_rate * 0.04))
    silence_long  = np.zeros(int(sample_rate * 0.12))

    for score in anomaly_scores:
        params = anomaly_to_sound_params(score)
        freq = params['frequency']
        amp  = params['amplitude']
        dur  = params['duration']
        norm = np.clip(-score, 0, 1)

        n = int(sample_rate * dur)
        t = np.linspace(0, dur, n, endpoint=False)

        if mode == "alarm":
            wave_data = amp * _rich_waveform(t, freq, "alarm")
        elif mode == "heartbeat":
            # Two quick beats like a heartbeat
            beat_dur = max(0.06, dur / 3)
            nb = int(sample_rate * beat_dur)
            tb = np.linspace(0, beat_dur, nb, endpoint=False)
            beat = amp * np.sin(2 * np.pi * freq * tb) * np.exp(-6 * tb / beat_dur)
            gap = np.zeros(int(sample_rate * 0.08))
            wave_data = np.concatenate([beat, gap, beat * 0.7])
        else:  # cinematic
            # Frequency sweep up for anomaly, chord for severe
            sweep = freq * (1 + 0.3 * norm * np.linspace(0, 1, n))
            phase = 2 * np.pi * np.cumsum(sweep) / sample_rate
            wave_data = amp * (
                0.5 * np.sin(phase) +
                0.3 * np.sin(phase * 2) +
                0.2 * np.sin(phase * 0.5)
            )

        wave_data = _apply_envelope(wave_data, sample_rate)
        segments.append(wave_data)
        segments.append(silence_short if norm < 0.5 else silence_long)

    if not segments:
        return b''

    combined = np.concatenate(segments)
    combined = np.clip(combined * 32767, -32767, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(combined.tobytes())
    return buf.getvalue()


def generate_powerline_hum(anomaly_scores: np.ndarray, sample_rate: int = 44100) -> bytes:
    """
    Generate a continuous powerline hum that warps in pitch/amplitude
    as anomalies occur — like electricity going wrong on a wire.
    """
    base_freq = 50.0  # 50Hz mains hum
    duration = max(5.0, len(anomaly_scores) * 0.1)
    n = int(sample_rate * duration)
    t = np.linspace(0, duration, n, endpoint=False)

    # Interpolate anomaly severity across the timeline
    if len(anomaly_scores) > 1:
        severity = np.clip(-anomaly_scores, 0, 1)
        xp = np.linspace(0, n - 1, len(severity))
        interp = np.interp(np.arange(n), xp, severity)
    else:
        interp = np.zeros(n)

    # Frequency modulated by anomaly severity (50Hz ± 20Hz wobble)
    freq_mod = base_freq + interp * 200
    phase = 2 * np.pi * np.cumsum(freq_mod) / sample_rate
    amp_mod = 0.15 + interp * 0.7

    wave_data = amp_mod * (
        np.sin(phase) +
        0.4 * np.sin(phase * 3) +   # 3rd harmonic
        0.2 * np.sin(phase * 5) +   # 5th harmonic
        0.15 * np.sin(phase * 7)    # 7th harmonic (buzzy feel)
    )
    wave_data = np.clip(wave_data * 32767, -32767, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(wave_data.tobytes())
    return buf.getvalue()


def load_processed(path: str = "powerline_anomaly_sonifier/data/processed/cleaned_data.parquet") -> pd.DataFrame:
    return pd.read_parquet(path)
