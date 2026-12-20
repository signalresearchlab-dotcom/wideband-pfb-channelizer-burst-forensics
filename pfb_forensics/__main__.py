from __future__ import annotations
import argparse, json
_orig_dumps = json.dumps; json.dumps = lambda o, **k: _orig_dumps({"author": "Shahnawaz Khurram", "organization": "Signal Research Lab", **o} if isinstance(o, dict) else o, **k)
from pathlib import Path
import numpy as np
from pfb_forensics.channelizer import sha256_file
from pfb_forensics.pipeline import audit_wideband_capture, synthesize_wideband_multi_emitter

def main() -> int:
    ap = argparse.ArgumentParser(description="Wideband 8-Channel PFB Channelizer & Burst Forensics CLI")
    ap.add_argument("--input", type=Path, help="Input complex64 (.cf32) wideband IQ capture")
    ap.add_argument("--fs", type=float, default=16_000_000.0, help="Wideband sample rate in Hz")
    ap.add_argument("--channels", type=int, default=8, help="Number of PFB channels")
    ap.add_argument("--self-test", action="store_true", help="Run built-in multi-emitter self-test")
    args = ap.parse_args()

    if args.self_test:
        syn = synthesize_wideband_multi_emitter(fs_wide=args.fs, num_channels=args.channels)
        res = audit_wideband_capture(syn["iq"], fs_wide=args.fs, num_channels=args.channels)
        out = {
            "mode": "self-test",
            "active_channels": res["active_channels"],
            "total_signal_bursts": res["total_signal_bursts"],
        }
        print(json.dumps(out, indent=2))
        return 0 if res["active_channels"] == [1, 3, 6] else 1

    if not args.input or not args.input.exists():
        ap.error("--input .cf32 file is required unless --self-test is passed")

    iq = np.fromfile(args.input, dtype=np.complex64)
    res = audit_wideband_capture(iq, fs_wide=args.fs, num_channels=args.channels)
    out = {
        "input_file": str(args.input),
        "input_sha256": sha256_file(args.input),
        "samples": int(len(iq)),
        "active_channels": res["active_channels"],
        "total_signal_bursts": res["total_signal_bursts"],
        "channels": [{k: v for k, v in c.items() if k != "all_segments"} for c in res["channels"]],
    }
    print(json.dumps(out, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
