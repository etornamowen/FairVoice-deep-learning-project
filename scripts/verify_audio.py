#!/usr/bin/env python
"""Verify every CREMA-D WAV is complete (RIFF data-chunk size matches the bytes on disk).
Deletes truncated files (e.g. from an interrupted download) so they are fetched again."""
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
audio = ROOT / "data" / "raw" / "crema_d" / "AudioWAV"
bad = []
for f in sorted(audio.glob("*.wav")):
    b = f.read_bytes()
    ok = len(b) > 44 and b[:4] == b"RIFF" and b[8:12] == b"WAVE"
    if ok:
        pos = 12
        ok = False
        while pos + 8 <= len(b):
            cid, size = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
            if cid == b"data":
                ok = pos + 8 + size <= len(b)
                break
            pos += 8 + size + (size & 1)
    if not ok:
        bad.append(f.name)
        if "--delete" in sys.argv:
            f.unlink()
for p in audio.glob("*.part"):
    p.unlink()
print(f"checked {len(list(audio.glob('*.wav'))) + (len(bad) if '--delete' in sys.argv else 0)} files, {len(bad)} incomplete{' (deleted)' if '--delete' in sys.argv else ''}")
sys.exit(1 if bad and "--delete" not in sys.argv else 0)
