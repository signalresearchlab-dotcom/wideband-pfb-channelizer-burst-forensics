import json, subprocess, sys
import numpy as np
import pytest
from pfb_forensics.channelizer import compute_papr_ccdf, design_pfb_prototype, measure_obw_and_papr, segment_bursts
from pfb_forensics.pipeline import audit_wideband_capture, synthesize_wideband_multi_emitter

@pytest.mark.unit
def test_pfb_prototype_unit_energy():
    h = design_pfb_prototype(num_channels=8, taps_per_channel=12)
    assert len(h) == 96
    assert abs(float(np.sum(h ** 2)) - 1.0) < 1e-12

@pytest.mark.unit
def test_burst_segmentation_preserves_sample_indices():
    rng = np.random.default_rng(7)
    x = 0.01 * (rng.normal(size=2000) + 1j * rng.normal(size=2000))
    x[500:1200] += 0.8 * np.exp(1j * 0.2 * np.arange(700))
    segs = segment_bursts(x, fs_sub=2_000_000.0)
    sigs = [s for s in segs if s["state"] == "SIGNAL"]
    assert len(sigs) == 1
    assert 480 <= sigs[0]["start_sample"] <= 520
    assert 1180 <= sigs[0]["end_sample"] <= 1220

@pytest.mark.unit
def test_obw_and_papr_ccdf_monotonic():
    t = np.arange(4096) / 2_000_000.0
    tone = np.exp(1j * 2 * np.pi * 100_000.0 * t)
    obw, papr = measure_obw_and_papr(tone, fs=2_000_000.0)
    assert obw < 20_000.0 and papr < 0.2
    grid, ccdf = compute_papr_ccdf(tone)
    assert np.all(np.diff(ccdf) <= 1e-12)

@pytest.mark.integration
def test_wideband_8ch_multi_emitter_recovery():
    syn = synthesize_wideband_multi_emitter(fs_wide=16_000_000.0, num_channels=8)
    res = audit_wideband_capture(syn["iq"], fs_wide=16_000_000.0, num_channels=8)
    assert res["active_channels"] == [1, 3, 6]
    assert res["total_signal_bursts"] >= 3

@pytest.mark.integration
def test_cli_self_test():
    r = subprocess.run([sys.executable, "-m", "pfb_forensics", "--self-test"], capture_output=True, text=True, check=True)
    data = json.loads(r.stdout)
    assert data["active_channels"] == [1, 3, 6]
