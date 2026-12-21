# Wideband 8-Channel Polyphase Filterbank (PFB) Channelizer & Burst Forensics

Industrial Python spectrum-monitoring and SIGINT baseband engine for critically sampled **M=8 Polyphase Filterbank channelization**, **SIGNAL / NOISE / UNCERTAIN** hysteresis burst segmentation with exact sample indices, **99% Occupied Bandwidth (OBW)**, and **PAPR CCDF** profiling.

## Processing Pipeline
1. **Kaiser-Windowed Prototype FIR (`96 taps`, `beta = 8.5`) & `M=8` Polyphase IFFT Bank:** Splits `16 MSPS` wideband complex IQ into `8 x 2 MSPS` sub-bands (`-8 MHz` to `+6 MHz`).
2. **Adaptive Hysteresis Burst Segmentation (`SIGNAL / NOISE / UNCERTAIN`):** Preserves exact `start_sample`, `end_sample`, duration (`us`), and SNR (`dB`) per burst without dropping uncertain edge transitions.
3. **Spectral & Envelope Forensics:** Computes **99% Occupied Bandwidth (OBW)** and **PAPR CCDF** (`P(PAPR > x)`) to distinguish multi-carrier OFDM bursts from single-carrier PSK and constant-envelope FSK bursts.

## Diagnostic Visualizations
![Wideband PSD and PFB Grid](plots/01_wideband_psd_and_pfb_grid.png)
![Waterfall Spectrogram](plots/02_wideband_waterfall_spectrogram.png)
![Channel Burst Segmentation](plots/03_pfb_channel_burst_segmentation.png)
![PAPR CCDF Comparison](plots/04_burst_papr_ccdf_comparison.png)

## Quickstart & CLI
```bash
pip install numpy matplotlib pytest
pytest -v
python3 -m pfb_forensics --self-test
python3 -m pfb_forensics --input data/wideband_16msps_8ch_multi_emitter.cf32 --fs 16000000
```

## Sample Capture & Provenance
- **IQ File:** `data/wideband_16msps_8ch_multi_emitter.cf32` (`complex64`, `16 MSPS`, 4 ms capture containing QPSK in Ch 1, OFDM in Ch 3, and FSK in Ch 6)
- **Audit Report & SHA-256:** `reports/pfb_forensics_report.json`
- **Verification Status:** `5/5 pytest` passing (`hardware_status: NOT_EXECUTED`).

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/wideband-pfb-channelizer-burst-forensics/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
