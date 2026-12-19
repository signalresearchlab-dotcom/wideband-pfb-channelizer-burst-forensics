from __future__ import annotations
import hashlib, math
from pathlib import Path
import numpy as np

def design_pfb_prototype(num_channels: int = 8, taps_per_channel: int = 12, beta: float = 8.5) -> np.ndarray:
    """Design normalized Kaiser-windowed sinc prototype filter for an M-channel PFB."""
    n_taps = num_channels * taps_per_channel
    n = np.arange(n_taps, dtype=np.float64) - (n_taps - 1) / 2.0
    h = np.sinc(0.85 * n / float(num_channels)) * np.kaiser(n_taps, beta=beta)
    h /= math.sqrt(float(np.sum(h ** 2)))
    return h

def pfb_channelize(iq: np.ndarray, num_channels: int = 8, taps_per_channel: int = 12) -> np.ndarray:
    """Critically sampled M-channel Polyphase Filterbank channelizer returning shape (num_channels, N_frames)."""
    x = np.asarray(iq, dtype=np.complex128).reshape(-1)
    h = design_pfb_prototype(num_channels=num_channels, taps_per_channel=taps_per_channel)
    n_frames = len(x) // num_channels
    x_trim = x[: n_frames * num_channels].reshape(n_frames, num_channels)
    # Standard polyphase commutator: branch k receives x[n*M - k]
    x_comm = np.zeros_like(x_trim)
    x_comm[:, 0] = x_trim[:, 0]
    for k in range(1, num_channels):
        x_comm[1:, k] = x_trim[:-1, num_channels - k]
    h_poly = h.reshape(taps_per_channel, num_channels)
    filtered = np.zeros((n_frames, num_channels), dtype=np.complex128)
    for k in range(num_channels):
        filtered[:, k] = np.convolve(x_comm[:, k], h_poly[:, k], mode="full")[:n_frames]
    subbands = np.fft.ifft(filtered, axis=1) * float(num_channels)
    return subbands.T

def segment_bursts(
    subband_iq: np.ndarray,
    fs_sub: float,
    snr_high_db: float = 18.0,
    snr_low_db: float = 10.0,
    min_burst_samples: int = 64,
    smooth_len: int = 16,
    noise_floor_ref: float | None = None,
) -> list[dict]:
    """Segment sub-band IQ into SIGNAL, UNCERTAIN, and NOISE intervals preserving exact sample indices."""
    x = np.asarray(subband_iq, dtype=np.complex128)
    pwr = np.abs(x) ** 2
    kernel = np.ones(smooth_len, dtype=np.float64) / float(smooth_len)
    env = np.convolve(pwr, kernel, mode="same")

    noise_floor = max(float(noise_floor_ref) if noise_floor_ref is not None else float(np.percentile(env, 25)), 1e-20)
    hi_thresh = noise_floor * (10.0 ** (snr_high_db / 10.0))
    lo_thresh = noise_floor * (10.0 ** (snr_low_db / 10.0))

    labels = np.zeros(len(x), dtype=np.int8)
    labels[env >= lo_thresh] = 1
    labels[env >= hi_thresh] = 2

    segments: list[dict] = []
    start = 0
    while start < len(labels):
        cur = int(labels[start])
        end = start + 1
        while end < len(labels) and int(labels[end]) == cur:
            end += 1
        if cur == 2 and (end - start) < min_burst_samples:
            cur = 1
        state_name = {0: "NOISE", 1: "UNCERTAIN", 2: "SIGNAL"}[cur]
        seg_iq = x[start:end]
        seg_pwr = max(float(np.mean(np.abs(seg_iq) ** 2)), 1e-20)
        snr_db = 10.0 * math.log10(seg_pwr / noise_floor)
        obw_99_hz, papr_db = measure_obw_and_papr(seg_iq, fs_sub) if cur == 2 else (0.0, 0.0)
        segments.append({
            "state": state_name,
            "start_sample": int(start),
            "end_sample": int(end),
            "num_samples": int(end - start),
            "duration_us": round(1e6 * (end - start) / fs_sub, 2),
            "snr_est_db": round(snr_db, 2),
            "obw_99_khz": round(obw_99_hz / 1e3, 2),
            "papr_db": round(papr_db, 2),
        })
        start = end
    return segments

def measure_obw_and_papr(iq_seg: np.ndarray, fs: float) -> tuple[float, float]:
    """Compute 99% Occupied Bandwidth (Hz) and Peak-to-Average Power Ratio (dB)."""
    x = np.asarray(iq_seg, dtype=np.complex128)
    if len(x) < 16:
        return 0.0, 0.0
    p = np.abs(x) ** 2
    mean_p = max(float(np.mean(p)), 1e-20)
    papr_db = 10.0 * math.log10(float(np.max(p)) / mean_p)

    n_fft = int(2 ** math.ceil(math.log2(len(x))))
    spec = np.abs(np.fft.fftshift(np.fft.fft(x * np.hanning(len(x)), n=n_fft))) ** 2
    cum = np.cumsum(spec) / max(float(np.sum(spec)), 1e-20)
    lo_idx = int(np.searchsorted(cum, 0.005))
    hi_idx = int(np.searchsorted(cum, 0.995))
    obw_hz = float(max(hi_idx - lo_idx, 1)) * (fs / float(n_fft))
    return obw_hz, papr_db

def compute_papr_ccdf(iq: np.ndarray, grid_db: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute Complementary Cumulative Distribution Function P(PAPR > x_dB)."""
    if grid_db is None:
        grid_db = np.linspace(0.0, 12.0, 121)
    x = np.asarray(iq, dtype=np.complex128)
    p = np.abs(x) ** 2
    mean_p = max(float(np.mean(p)), 1e-20)
    inst_papr_db = 10.0 * np.log10(np.maximum(p / mean_p, 1e-12))
    ccdf = np.array([float(np.mean(inst_papr_db > g)) for g in grid_db], dtype=np.float64)
    return grid_db, np.maximum(ccdf, 1e-5)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
