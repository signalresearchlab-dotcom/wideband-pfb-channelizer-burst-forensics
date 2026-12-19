from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from pfb_forensics.channelizer import (
    compute_papr_ccdf,
    pfb_channelize,
    segment_bursts,
    sha256_file,
)

def synthesize_wideband_multi_emitter(
    fs_wide: float = 16_000_000.0,
    num_channels: int = 8,
    duration_ms: float = 4.0,
    noise_sigma: float = 0.04,
    seed: int = 2026,
) -> dict:
    """Synthesize a 16 MSPS wideband complex64 capture with 3 distinct burst emitters in PFB channels."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(fs_wide * duration_ms * 1e-3))
    t = np.arange(n_samples, dtype=np.float64) / fs_wide
    iq = (rng.normal(0.0, noise_sigma, n_samples) + 1j * rng.normal(0.0, noise_sigma, n_samples)) / math.sqrt(2.0)

    # Channel frequencies for critically sampled M=8 PFB: k in [0..7] -> signed [-4..3] * (fs_wide / 8)
    ch_spacing = fs_wide / float(num_channels)

    # Emitter 1: Channel 1 (+2.0 MHz), QPSK burst from 0.6 ms to 1.8 ms
    s1, e1 = int(0.0006 * fs_wide), int(0.0018 * fs_wide)
    syms1 = ((2 * rng.integers(0, 2, (e1 - s1) // 8 + 1) - 1) + 1j * (2 * rng.integers(0, 2, (e1 - s1) // 8 + 1) - 1)) / math.sqrt(2.0)
    bb1 = np.repeat(syms1, 8)[: e1 - s1]
    iq[s1:e1] += 0.55 * bb1 * np.exp(1j * 2.0 * math.pi * (1.0 * ch_spacing) * t[s1:e1])

    # Emitter 2: Channel 3 (+6.0 MHz), Multi-tone OFDM burst (high PAPR) from 1.4 ms to 3.1 ms
    s2, e2 = int(0.0014 * fs_wide), int(0.0031 * fs_wide)
    t2 = np.arange(e2 - s2, dtype=np.float64) / fs_wide
    ofdm = np.zeros(e2 - s2, dtype=np.complex128)
    for sc in range(-6, 7):
        if sc == 0:
            continue
        ph = rng.uniform(0, 2 * math.pi)
        ofdm += np.exp(1j * (2.0 * math.pi * (sc * 65_000.0) * t2 + ph))
    ofdm /= math.sqrt(float(np.mean(np.abs(ofdm) ** 2)))
    iq[s2:e2] += 0.65 * ofdm * np.exp(1j * 2.0 * math.pi * (3.0 * ch_spacing) * t[s2:e2])

    # Emitter 3: Channel 6 (-4.0 MHz), Continuous-phase FSK burst from 2.2 ms to 3.6 ms
    s3, e3 = int(0.0022 * fs_wide), int(0.0036 * fs_wide)
    bits3 = 2.0 * rng.integers(0, 2, (e3 - s3) // 16 + 1) - 1.0
    freq_dev = np.repeat(bits3, 16)[: e3 - s3] * 140_000.0
    phase3 = np.cumsum(2.0 * math.pi * freq_dev / fs_wide)
    iq[s3:e3] += 0.50 * np.exp(1j * phase3) * np.exp(1j * 2.0 * math.pi * (-2.0 * ch_spacing) * t[s3:e3])

    return {
        "iq": iq.astype(np.complex64),
        "fs_wide": fs_wide,
        "num_channels": num_channels,
        "expected_active_channels": [1, 3, 6],
    }

def audit_wideband_capture(
    iq: np.ndarray,
    fs_wide: float = 16_000_000.0,
    num_channels: int = 8,
    taps_per_channel: int = 12,
) -> dict:
    """Run 8-channel PFB channelizer + SIGNAL/NOISE/UNCERTAIN burst segmentation + OBW & PAPR CCDF."""
    subbands = pfb_channelize(iq, num_channels=num_channels, taps_per_channel=taps_per_channel)
    fs_sub = fs_wide / float(num_channels)
    channels_report = []
    active_channels = []
    total_signal_bursts = 0

    global_nf = float(np.median(np.abs(subbands) ** 2))
    for ch in range(num_channels):
        signed_idx = ch if ch < num_channels // 2 else ch - num_channels
        center_mhz = (signed_idx * fs_sub) / 1e6
        segs = segment_bursts(subbands[ch], fs_sub=fs_sub, noise_floor_ref=global_nf)
        sig_segs = [s for s in segs if s["state"] == "SIGNAL"]
        unc_segs = [s for s in segs if s["state"] == "UNCERTAIN"]
        if sig_segs:
            active_channels.append(ch)
            total_signal_bursts += len(sig_segs)
        channels_report.append({
            "channel": ch,
            "center_offset_mhz": round(center_mhz, 3),
            "signal_burst_count": len(sig_segs),
            "uncertain_interval_count": len(unc_segs),
            "signal_bursts": sig_segs,
            "all_segments": segs,
        })

    return {
        "fs_wide_hz": fs_wide,
        "fs_subband_hz": fs_sub,
        "num_channels": num_channels,
        "active_channels": active_channels,
        "total_signal_bursts": total_signal_bursts,
        "channels": channels_report,
        "subbands": subbands,
    }
