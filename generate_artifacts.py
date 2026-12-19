import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pfb_forensics.channelizer import compute_papr_ccdf, sha256_file
from pfb_forensics.pipeline import audit_wideband_capture, synthesize_wideband_multi_emitter

def main():
    syn = synthesize_wideband_multi_emitter(fs_wide=16_000_000.0, num_channels=8, duration_ms=4.0, seed=2026)
    iq = syn["iq"]
    iq_path = Path("data/wideband_16msps_8ch_multi_emitter.cf32")
    iq.tofile(iq_path)

    res = audit_wideband_capture(iq, fs_wide=16_000_000.0, num_channels=8)
    subbands = res["subbands"]

    # Plot 1: Wideband 16 MSPS PSD with 8 PFB Sub-Band Channel Boundaries
    n_fft = 16384
    psd = 20.0 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(iq[:n_fft] * np.hanning(n_fft)))) + 1e-12)
    freqs_mhz = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / 16_000_000.0)) / 1e6
    plt.figure(figsize=(8.6, 4.2), dpi=140)
    plt.plot(freqs_mhz, psd - np.max(psd), lw=1.0, color="#1f77b4", label="16 MSPS Wideband IQ PSD")
    for edge in np.linspace(-8.0, 8.0, 9):
        plt.axvline(edge, color="#d62728", ls=":", lw=0.9, alpha=0.7)
    plt.grid(True, alpha=0.3)
    plt.xlabel("Baseband Frequency Offset (MHz)")
    plt.ylabel("Normalized PSD (dB)")
    plt.title("16 MSPS Wideband Spectrum & 8-Channel Polyphase Filterbank Grid (2 MHz / ch)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/01_wideband_psd_and_pfb_grid.png")
    plt.close()

    # Plot 2: Wideband Time-Frequency Waterfall Spectrogram
    plt.figure(figsize=(8.6, 4.3), dpi=140)
    plt.specgram(iq, NFFT=512, Fs=16.0, noverlap=256, cmap="viridis")
    plt.xlabel("Time (us)")
    plt.ylabel("Frequency Offset (MHz)")
    plt.title("Time-Frequency Waterfall: QPSK (Ch 1), OFDM (Ch 3) & FSK (Ch 6) Bursts")
    plt.colorbar(label="Power (dB)")
    plt.tight_layout()
    plt.savefig("plots/02_wideband_waterfall_spectrogram.png")
    plt.close()

    # Plot 3: Per-Channel Envelope & SIGNAL/UNCERTAIN/NOISE Segmentation Timeline
    fig, axes = plt.subplots(3, 1, figsize=(8.8, 5.6), dpi=140, sharex=True)
    for ax, ch_id, title in zip(
        axes,
        [1, 3, 6],
        [
            "Channel 1 (+2.0 MHz): QPSK Burst Segmentation",
            "Channel 3 (+6.0 MHz): Multi-Carrier OFDM Burst Segmentation",
            "Channel 6 (-4.0 MHz): Continuous-Phase FSK Burst Segmentation",
        ],
    ):
        sb = subbands[ch_id]
        t_ms = np.arange(len(sb)) / 2000.0
        ax.plot(t_ms, np.abs(sb), lw=0.8, color="#1f77b4")
        for seg in res["channels"][ch_id]["signal_bursts"]:
            ax.axvspan(seg["start_sample"] / 2000.0, seg["end_sample"] / 2000.0, color="#2ca02c", alpha=0.25, label="SIGNAL Gate")
        ax.set_ylabel("|IQ|")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (ms)")
    plt.tight_layout()
    plt.savefig("plots/03_pfb_channel_burst_segmentation.png")
    plt.close()

    # Plot 4: PAPR CCDF Comparison Across Demodulated Bursts (OFDM vs QPSK vs FSK)
    plt.figure(figsize=(7.8, 4.4), dpi=140)
    for ch_id, lbl, col in [
        (3, "Channel 3: Multi-Carrier OFDM Burst (High PAPR)", "#d62728"),
        (1, "Channel 1: Single-Carrier QPSK Burst", "#1f77b4"),
        (6, "Channel 6: Constant-Envelope FSK Burst", "#2ca02c"),
    ]:
        sig = res["channels"][ch_id]["signal_bursts"][0]
        seg_iq = subbands[ch_id][sig["start_sample"] : sig["end_sample"]]
        grid, ccdf = compute_papr_ccdf(seg_iq)
        plt.semilogy(grid, ccdf, lw=2.0, color=col, label=f"{lbl} (Peak={sig['papr_db']:.1f} dB)")
    plt.grid(True, which="both", alpha=0.35)
    plt.xlabel("PAPR Threshold x (dB)")
    plt.ylabel("CCDF = P(PAPR > x)")
    plt.title("Sub-Band Burst Peak-to-Average Power Ratio (PAPR) CCDF Forensics")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/04_burst_papr_ccdf_comparison.png")
    plt.close()

    report = {
        "capture_file": str(iq_path),
        "capture_sha256": sha256_file(iq_path),
        "fs_wide_hz": 16_000_000.0,
        "num_channels": 8,
        "active_channels": res["active_channels"],
        "total_signal_bursts": res["total_signal_bursts"],
        "active_channel_metrics": [
            {k: v for k, v in res["channels"][c].items() if k != "all_segments"}
            for c in res["active_channels"]
        ],
        "hardware_status": "NOT_EXECUTED (synthetic 16 MSPS complex64 multi-emitter benchmark)",
    }
    Path("reports/pfb_forensics_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
