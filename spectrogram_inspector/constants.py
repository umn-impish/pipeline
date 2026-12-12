from datetime import datetime, timezone
from typing import Tuple

import numpy as np

NUM_BINS = 1000
NUM_CHANNELS = 4
DEFAULT_ADC_CHANNELS = NUM_BINS
PACKET_BYTES = 4 + 1 + (NUM_CHANNELS * NUM_BINS * 4)  # 16,005 bytes
DT_SEC = 1.0 / 32.0
YSCALE_SNAPS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
MAX_BINS_AXIS = 4096
MINI_Y_MIN = 0.0
MINI_Y_MAX = float(NUM_BINS)

CHANNEL_NAMES = [
    "D0 LYSO",
    "D1 uncoll YAP",
    "D2 coll YAP",
    "D3 coll YAP",
    "Sum All 4",
]

OVERFLOW_NAMES = [
    "Clamp to Max (65535)",
    "Set Overflow to 0",
]


def format_utc(unix_sec: float) -> str:
    if not np.isfinite(unix_sec):
        return "--"
    try:
        dt = datetime.fromtimestamp(unix_sec, tz=timezone.utc)
        ms = int(round((unix_sec - np.floor(unix_sec)) * 1000.0))
        if ms >= 1000:
            ms = 999
        return f"{dt:%Y-%m-%dT%H:%M:%S}.{ms:03d}Z"
    except (OverflowError, OSError, ValueError):
        return f"{unix_sec:.2f}s"


def format_utc_short(unix_sec: float, show_subsec: bool = False) -> str:
    if not np.isfinite(unix_sec):
        return "--"
    try:
        dt = datetime.fromtimestamp(unix_sec, tz=timezone.utc)
        if show_subsec:
            ds = int(round((unix_sec - np.floor(unix_sec)) * 10.0))
            if ds >= 10:
                ds = 9
            return f"{dt:%H:%M:%S}.{ds}"
        return f"{dt:%H:%M:%S}"
    except (OverflowError, OSError, ValueError):
        return f"{unix_sec:.1f}s"
