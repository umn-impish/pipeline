import bz2
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from .constants import DT_SEC, MAX_BINS_AXIS, NUM_BINS, NUM_CHANNELS, PACKET_BYTES

_PARALLEL_BINCOUNT_THRESHOLD = 250_000


def _cpu_workers(cap: int | None = None) -> int:
    n = os.cpu_count() or 1
    if cap is not None:
        return max(1, min(n, cap))
    return max(1, n)


def _parallel_bincount(
    flat_idx: np.ndarray, weights: np.ndarray, minlength: int
) -> np.ndarray:
    """Compute weighted bincount across all CPU cores for large entry arrays."""
    n = int(flat_idx.size)
    workers = _cpu_workers()
    if workers <= 1 or n < _PARALLEL_BINCOUNT_THRESHOLD:
        return np.bincount(flat_idx, weights=weights, minlength=minlength).astype(
            np.int64, copy=False
        )

    workers = min(workers, max(1, n // 65536))
    if workers <= 1:
        return np.bincount(flat_idx, weights=weights, minlength=minlength).astype(
            np.int64, copy=False
        )

    bounds = np.linspace(0, n, workers + 1, dtype=np.int64)

    def _chunk(s: int, e: int) -> np.ndarray:
        return np.bincount(
            flat_idx[s:e], weights=weights[s:e], minlength=minlength
        ).astype(np.int64, copy=False)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        partials = list(
            pool.map(
                lambda se: _chunk(int(se[0]), int(se[1])),
                zip(bounds[:-1], bounds[1:]),
            )
        )

    acc = partials[0].copy()
    for p in partials[1:]:
        acc += p
    return acc


def _process_single_asdf(
    path_str: str,
) -> (
    tuple[
        np.ndarray,
        int,
        int,
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
    | None
):
    """Parse and sort one Level 1 ASDF file in a worker process."""
    p = Path(path_str)
    try:
        edges_unix, file_n_adc, det_map = _load_single_level1(p)
    except Exception as exc:
        raise ValueError(f"Failed to read Level 1 ASDF {p.name}: {exc}") from exc

    n_pkts = max(0, len(edges_unix) - 1)
    if n_pkts == 0:
        return None

    max_adc_seen = file_n_adc
    chunk_t: List[np.ndarray] = []
    chunk_c: List[np.ndarray] = []
    chunk_a: List[np.ndarray] = []
    chunk_cnt: List[np.ndarray] = []

    for det_idx, (r_arr, a_arr, cnt_arr) in det_map.items():
        if det_idx < 0 or det_idx >= NUM_CHANNELS or cnt_arr.size == 0:
            continue
        valid = (r_arr >= 0) & (r_arr < n_pkts) & (cnt_arr > 0)
        if not np.any(valid):
            continue
        rv = r_arr[valid]
        av = a_arr[valid]
        cv = cnt_arr[valid]
        if av.size > 0:
            max_adc_seen = max(max_adc_seen, int(av.max()) + 1)
        chunk_t.append(rv.astype(np.int32))
        chunk_c.append(np.full(rv.shape[0], det_idx, dtype=np.uint8))
        chunk_a.append(av.astype(np.uint16))
        chunk_cnt.append(cv.astype(np.uint32))

    if chunk_t:
        cat_t = np.concatenate(chunk_t)
        cat_c = np.concatenate(chunk_c)
        cat_a = np.concatenate(chunk_a)
        cat_cnt = np.concatenate(chunk_cnt)

        order = np.argsort(cat_t, kind="mergesort")
        cat_t = cat_t[order]
        cat_c = cat_c[order]
        cat_a = cat_a[order]
        cat_cnt = cat_cnt[order]
        per_frame_nz = np.bincount(cat_t.astype(np.int64), minlength=n_pkts).astype(
            np.int64
        )
    else:
        cat_t = np.empty(0, dtype=np.int32)
        cat_c = np.empty(0, dtype=np.uint8)
        cat_a = np.empty(0, dtype=np.uint16)
        cat_cnt = np.empty(0, dtype=np.uint32)
        per_frame_nz = np.zeros(n_pkts, dtype=np.int64)

    return (
        edges_unix[:n_pkts],
        max_adc_seen,
        n_pkts,
        cat_t,
        cat_c,
        cat_a,
        cat_cnt,
        per_frame_nz,
    )


def _process_single_bz2(
    path_str: str,
) -> (
    tuple[
        np.ndarray,
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
    | None
):
    """Decompress and extract sparse entries from one .bz2/binary packet file."""
    p = Path(path_str)
    try:
        if p.name.endswith(".bz2") or p.suffix == ".bz2":
            with bz2.open(p, "rb") as f:
                buf = f.read()
        else:
            buf = p.read_bytes()
    except Exception as exc:
        raise ValueError(f"Failed to read {p.name}: {exc}") from exc

    n_pkts = len(buf) // PACKET_BYTES
    if n_pkts == 0:
        return None

    raw_u32 = np.frombuffer(memoryview(buf)[: n_pkts * PACKET_BYTES], dtype=np.uint8)
    raw_2d = raw_u32.reshape(n_pkts, PACKET_BYTES)

    ts_arr = raw_2d[:, 0:4].copy().view("<u4").reshape(n_pkts).astype(np.float64)
    frame_arr = raw_2d[:, 4].astype(np.float64)
    left_edges = ts_arr + (frame_arr * DT_SEC)

    spec_u32 = (
        raw_2d[:, 5 : 5 + NUM_CHANNELS * NUM_BINS * 4]
        .copy()
        .view("<u4")
        .reshape(n_pkts, NUM_CHANNELS, NUM_BINS)
    )

    nz_p, nz_c, nz_a = np.nonzero(spec_u32)
    cnt_vals = spec_u32[nz_p, nz_c, nz_a]
    per_frame_nz = np.bincount(nz_p, minlength=n_pkts).astype(np.int64)

    return (
        left_edges,
        n_pkts,
        nz_p.astype(np.int32),
        nz_c.astype(np.uint8),
        nz_a.astype(np.uint16),
        cnt_vals.astype(np.uint32),
        per_frame_nz,
    )


def _load_single_level1(
    path: Path,
) -> tuple[np.ndarray, int, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Load a Level 1 ASDF file using Level1 from pipeline.level1."""
    from pipeline.level1 import Level1

    lvl = Level1(path)
    try:
        t_edges = lvl.time_edges
        if hasattr(t_edges, "unix"):
            edges_unix = np.asarray(t_edges.unix, dtype=np.float64)
        else:
            edges_arr = np.asarray(t_edges, dtype=np.float64)
            edges_unix = (
                (edges_arr * t_edges.unit).to("s").value
                if hasattr(t_edges, "unit")
                else edges_arr
            )

        y_edges = lvl.adc_edges
        y_arr = np.asarray(
            y_edges.value if hasattr(y_edges, "value") else y_edges, dtype=np.float64
        )
        n_adc = max(NUM_BINS, max(0, len(y_arr) - 1))

        det_coo: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for det_idx, mat in lvl.counts.items():
            coo = mat.tocoo() if hasattr(mat, "tocoo") else None
            if coo is not None:
                det_coo[int(det_idx)] = (
                    np.asarray(coo.row, dtype=np.int32),
                    np.asarray(coo.col, dtype=np.uint16),
                    np.asarray(coo.data, dtype=np.uint32),
                )
            else:
                arr = np.asarray(mat.toarray() if hasattr(mat, "toarray") else mat)
                if arr.ndim == 2:
                    r, c = np.nonzero(arr)
                    det_coo[int(det_idx)] = (
                        r.astype(np.int32),
                        c.astype(np.uint16),
                        arr[r, c].astype(np.uint32),
                    )
        return edges_unix, n_adc, det_coo
    finally:
        lvl.close()


@dataclass
class PacketDataset:
    label: str
    n_time: int
    n_adc: int
    time_edges_unix: np.ndarray  # shape (n_time + 1,), float64
    adc_edges: np.ndarray  # shape (n_adc + 1,), float64
    frame_offsets: np.ndarray  # shape (n_time + 1,), int64
    entry_t_idx: np.ndarray  # shape (n_entries,), int32
    entry_ch: np.ndarray  # shape (n_entries,), uint8
    entry_adc: np.ndarray  # shape (n_entries,), uint16
    entry_counts: np.ndarray  # shape (n_entries,), uint32

    @classmethod
    def from_asdf_files(
        cls, paths: Sequence[str | os.PathLike[str]]
    ) -> "PacketDataset":
        sorted_paths = sorted((Path(p) for p in paths), key=lambda p: p.name)
        if not sorted_paths:
            raise ValueError("No .asdf files provided.")

        all_edges: List[np.ndarray] = []
        frame_offsets_list: List[np.ndarray] = [np.zeros(1, dtype=np.int64)]
        all_t_idx: List[np.ndarray] = []
        all_ch: List[np.ndarray] = []
        all_adc: List[np.ndarray] = []
        all_counts: List[np.ndarray] = []

        total_frames = 0
        running_entries = 0
        max_adc_seen = NUM_BINS

        path_strs = [str(p) for p in sorted_paths]
        workers = _cpu_workers(len(path_strs))
        if workers > 1:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                results = list(pool.map(_process_single_asdf, path_strs))
        else:
            results = [_process_single_asdf(ps) for ps in path_strs]

        for item in results:
            if item is None:
                continue
            (
                edges_slice,
                file_max_adc,
                n_pkts,
                local_t,
                cat_c,
                cat_a,
                cat_cnt,
                per_frame_nz,
            ) = item
            max_adc_seen = max(max_adc_seen, file_max_adc)
            all_edges.append(edges_slice)

            chunk_offsets = np.empty(n_pkts + 1, dtype=np.int64)
            chunk_offsets[0] = running_entries
            np.cumsum(per_frame_nz, out=chunk_offsets[1:])
            chunk_offsets[1:] += running_entries
            frame_offsets_list.append(chunk_offsets[1:])

            if local_t.size > 0:
                all_t_idx.append(local_t + np.int32(total_frames))
                all_ch.append(cat_c)
                all_adc.append(cat_a)
                all_counts.append(cat_cnt)
                running_entries += int(local_t.size)

            total_frames += n_pkts

        if total_frames == 0:
            raise ValueError("No valid science frames found in .asdf input(s).")

        edges_cat = np.concatenate(all_edges)
        time_edges_unix = np.empty(total_frames + 1, dtype=np.float64)
        time_edges_unix[:total_frames] = edges_cat
        time_edges_unix[total_frames] = float(edges_cat[-1]) + DT_SEC

        frame_offsets = np.concatenate(frame_offsets_list)
        entry_t_idx = (
            np.concatenate(all_t_idx) if all_t_idx else np.empty(0, dtype=np.int32)
        )
        entry_ch = np.concatenate(all_ch) if all_ch else np.empty(0, dtype=np.uint8)
        entry_adc = np.concatenate(all_adc) if all_adc else np.empty(0, dtype=np.uint16)
        entry_counts = (
            np.concatenate(all_counts) if all_counts else np.empty(0, dtype=np.uint32)
        )

        n_adc = max(NUM_BINS, max_adc_seen)
        adc_edges = np.arange(n_adc + 1, dtype=np.float64)

        label = (
            sorted_paths[0].name
            if len(sorted_paths) == 1
            else f"Clump ({len(sorted_paths)} .asdf files)"
        )

        return cls(
            label=label,
            n_time=total_frames,
            n_adc=n_adc,
            time_edges_unix=time_edges_unix,
            adc_edges=adc_edges,
            frame_offsets=frame_offsets,
            entry_t_idx=entry_t_idx,
            entry_ch=entry_ch,
            entry_adc=entry_adc,
            entry_counts=entry_counts,
        )

    @classmethod
    def from_files(cls, paths: Sequence[str | os.PathLike[str]]) -> "PacketDataset":
        sorted_paths = sorted((Path(p) for p in paths), key=lambda p: p.name)
        if not sorted_paths:
            raise ValueError("No files provided.")
        asdf_paths = [p for p in sorted_paths if p.suffix == ".asdf"]
        other_paths = [p for p in sorted_paths if p.suffix != ".asdf"]
        if asdf_paths and other_paths:
            raise ValueError("Cannot clump .asdf files together with binary/bz2 files.")
        if asdf_paths:
            return cls.from_asdf_files(asdf_paths)
        return cls.from_bz2_files(other_paths)

    @classmethod
    def from_bz2_files(cls, paths: Sequence[str | os.PathLike[str]]) -> "PacketDataset":
        sorted_paths = sorted(
            (Path(p) for p in paths),
            key=lambda p: p.name,
        )
        if not sorted_paths:
            raise ValueError("No .bz2 files provided.")

        all_edges: List[np.ndarray] = []
        frame_offsets_list: List[np.ndarray] = [np.zeros(1, dtype=np.int64)]
        all_t_idx: List[np.ndarray] = []
        all_ch: List[np.ndarray] = []
        all_adc: List[np.ndarray] = []
        all_counts: List[np.ndarray] = []

        total_frames = 0
        running_entries = 0

        path_strs = [str(p) for p in sorted_paths]
        workers = _cpu_workers(len(path_strs))
        if workers > 1:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                results = list(pool.map(_process_single_bz2, path_strs))
        else:
            results = [_process_single_bz2(ps) for ps in path_strs]

        for item in results:
            if item is None:
                continue
            left_edges, n_pkts, nz_p, nz_c, nz_a, cnt_vals, per_frame_nz = item
            all_edges.append(left_edges)

            chunk_offsets = np.empty(n_pkts + 1, dtype=np.int64)
            chunk_offsets[0] = running_entries
            np.cumsum(per_frame_nz, out=chunk_offsets[1:])
            chunk_offsets[1:] += running_entries
            frame_offsets_list.append(chunk_offsets[1:])

            if nz_p.size > 0:
                all_t_idx.append(nz_p + np.int32(total_frames))
                all_ch.append(nz_c)
                all_adc.append(nz_a)
                all_counts.append(cnt_vals)
                running_entries += int(nz_p.size)

            total_frames += n_pkts

        if total_frames == 0:
            raise ValueError("No valid science packets found in .bz2 input(s).")

        edges_cat = np.concatenate(all_edges)
        time_edges_unix = np.empty(total_frames + 1, dtype=np.float64)
        time_edges_unix[:total_frames] = edges_cat
        time_edges_unix[total_frames] = float(edges_cat[-1]) + DT_SEC

        frame_offsets = np.concatenate(frame_offsets_list)
        entry_t_idx = (
            np.concatenate(all_t_idx) if all_t_idx else np.empty(0, dtype=np.int32)
        )
        entry_ch = np.concatenate(all_ch) if all_ch else np.empty(0, dtype=np.uint8)
        entry_adc = np.concatenate(all_adc) if all_adc else np.empty(0, dtype=np.uint16)
        entry_counts = (
            np.concatenate(all_counts) if all_counts else np.empty(0, dtype=np.uint32)
        )

        label = (
            sorted_paths[0].name
            if len(sorted_paths) == 1
            else f"Clump ({len(sorted_paths)} .bz2 files)"
        )

        adc_edges = np.arange(NUM_BINS + 1, dtype=np.float64)

        return cls(
            label=label,
            n_time=total_frames,
            n_adc=NUM_BINS,
            time_edges_unix=time_edges_unix,
            adc_edges=adc_edges,
            frame_offsets=frame_offsets,
            entry_t_idx=entry_t_idx,
            entry_ch=entry_ch,
            entry_adc=entry_adc,
            entry_counts=entry_counts,
        )


@dataclass
class RebinnedWindow:
    grid_counts: np.ndarray  # shape (out_t, out_a), uint16
    out_t: int
    out_a: int
    times: np.ndarray  # shape (out_t + 1,), float64
    adc_edges: np.ndarray  # shape (out_a + 1,), float64
    max_counts: int
    overflow_count: int


def available_xscales(max_bins: int) -> List[int]:
    cap = max(1, max_bins)
    scales: List[int] = []
    cur = 1
    while cur <= cap:
        scales.append(cur)
        cur *= 2
    return scales or [1]


def nearest_snap(target: int, allowed: Sequence[int]) -> int:
    if not allowed:
        return 1
    return min(allowed, key=lambda cand: (abs(target - cand), cand))


def to_plot_array(raw: np.ndarray, log_scale: bool) -> np.ndarray:
    arr = np.maximum(raw, 0.0)
    if log_scale:
        return np.log1p(arr)
    return arr


def inferno_lut(n_colors: int = 256) -> np.ndarray:
    x = np.linspace(0.0, 1.0, n_colors, dtype=np.float32)
    r = np.empty_like(x)
    g = np.empty_like(x)
    b = np.empty_like(x)

    m1 = x < 0.25
    u1 = np.clip(x[m1] / 0.25, 0.0, 1.0)
    r[m1], g[m1], b[m1] = 6.0 + 72.0 * u1, 2.0 + 10.0 * u1, 24.0 + 82.0 * u1

    m2 = (x >= 0.25) & (x < 0.55)
    u2 = np.clip((x[m2] - 0.25) / 0.30, 0.0, 1.0)
    r[m2], g[m2], b[m2] = 78.0 + 114.0 * u2, 12.0 + 28.0 * u2, 106.0 - 22.0 * u2

    m3 = (x >= 0.55) & (x < 0.82)
    u3 = np.clip((x[m3] - 0.55) / 0.27, 0.0, 1.0)
    r[m3], g[m3], b[m3] = 192.0 + 58.0 * u3, 40.0 + 115.0 * u3, 84.0 - 66.0 * u3

    m4 = x >= 0.82
    u4 = np.clip((x[m4] - 0.82) / 0.18, 0.0, 1.0)
    r[m4], g[m4], b[m4] = 250.0 + 5.0 * u4, 155.0 + 98.0 * u4, 18.0 + 160.0 * u4

    return np.stack(
        [
            np.clip(np.rint(r), 0, 255).astype(np.uint8),
            np.clip(np.rint(g), 0, 255).astype(np.uint8),
            np.clip(np.rint(b), 0, 255).astype(np.uint8),
            np.full(n_colors, 255, dtype=np.uint8),
        ],
        axis=-1,
    )


def _channel_mask(ch_arr: np.ndarray, channel_idx: int) -> np.ndarray:
    if channel_idx == 4:
        return ch_arr < NUM_CHANNELS
    return ch_arr == channel_idx


def build_overview_grid(
    ds: PacketDataset, channel_idx: int, max_cols: int = MAX_BINS_AXIS
) -> Tuple[np.ndarray, int, int]:
    rows = min(max(1, ds.n_adc), MAX_BINS_AXIS)
    if ds.n_time == 0 or ds.time_edges_unix.size < 2 or ds.entry_counts.size == 0:
        return np.zeros((1, rows), dtype=np.uint16), 1, rows

    t_min = float(ds.time_edges_unix[0])
    t_max = float(ds.time_edges_unix[-1])
    span = max(t_max - t_min, DT_SEC)
    cols = max(
        1, min(int(np.ceil(span / DT_SEC)), max(1, min(max_cols, MAX_BINS_AXIS)))
    )

    frame_times = ds.time_edges_unix[: ds.n_time]
    frac = np.clip((frame_times - t_min) / span, 0.0, 1.0)
    frame_cols = np.minimum((frac * cols).astype(np.int64), cols - 1)

    mask = _channel_mask(ds.entry_ch, channel_idx) & (ds.entry_adc < rows)
    if not np.any(mask):
        return np.zeros((cols, rows), dtype=np.uint16), cols, rows

    e_cols = frame_cols[ds.entry_t_idx[mask]]
    e_adc = ds.entry_adc[mask].astype(np.int64)
    e_cnt = ds.entry_counts[mask].astype(np.int64)

    flat_idx = e_cols * rows + e_adc
    acc = _parallel_bincount(flat_idx, e_cnt, cols * rows)
    grid = np.minimum(acc, 65535).astype(np.uint16).reshape(cols, rows)
    return grid, cols, rows


def rebin_window_fast(
    ds: PacketDataset,
    channel_idx: int,
    t0: float,
    t1: float,
    xscale: int,
    yscale: int,
    zero_on_overflow: bool,
) -> RebinnedWindow:
    xs = max(1, int(xscale))
    ys = max(1, int(yscale))
    start_t = min(float(t0), float(t1))
    end_t = max(float(t0), float(t1), start_t + DT_SEC)
    span = end_t - start_t

    raw_t_bins = max(1, min(int(np.ceil(span / DT_SEC)), MAX_BINS_AXIS))
    out_t = max(1, (raw_t_bins + xs - 1) // xs)
    out_a = max(1, (max(1, ds.n_adc) + ys - 1) // ys)

    times = start_t + (np.arange(out_t + 1, dtype=np.float64) / float(out_t)) * span
    adc_edges = np.minimum(np.arange(out_a + 1, dtype=np.int64) * ys, ds.n_adc).astype(
        np.float64
    )

    if ds.n_time == 0 or ds.entry_counts.size == 0:
        return RebinnedWindow(
            grid_counts=np.zeros((out_t, out_a), dtype=np.uint16),
            out_t=out_t,
            out_a=out_a,
            times=times,
            adc_edges=adc_edges,
            max_counts=0,
            overflow_count=0,
        )

    frame_times = ds.time_edges_unix[: ds.n_time]
    f_start = max(0, int(np.searchsorted(frame_times, start_t, side="left")) - 1)
    f_end = min(ds.n_time, int(np.searchsorted(frame_times, end_t, side="right")))

    if f_end <= f_start:
        return RebinnedWindow(
            grid_counts=np.zeros((out_t, out_a), dtype=np.uint16),
            out_t=out_t,
            out_a=out_a,
            times=times,
            adc_edges=adc_edges,
            max_counts=0,
            overflow_count=0,
        )

    e_start = int(ds.frame_offsets[f_start])
    e_end = int(ds.frame_offsets[f_end])
    if e_end <= e_start:
        return RebinnedWindow(
            grid_counts=np.zeros((out_t, out_a), dtype=np.uint16),
            out_t=out_t,
            out_a=out_a,
            times=times,
            adc_edges=adc_edges,
            max_counts=0,
            overflow_count=0,
        )

    sl_t = ds.entry_t_idx[e_start:e_end]
    sl_ch = ds.entry_ch[e_start:e_end]
    sl_adc = ds.entry_adc[e_start:e_end]
    sl_cnt = ds.entry_counts[e_start:e_end]

    ft_slice = frame_times[sl_t]
    in_win = (
        (ft_slice >= start_t) & (ft_slice <= end_t) & _channel_mask(sl_ch, channel_idx)
    )
    if not np.any(in_win):
        return RebinnedWindow(
            grid_counts=np.zeros((out_t, out_a), dtype=np.uint16),
            out_t=out_t,
            out_a=out_a,
            times=times,
            adc_edges=adc_edges,
            max_counts=0,
            overflow_count=0,
        )

    rel = np.clip((ft_slice[in_win] - start_t) / span, 0.0, 0.999_999_999)
    t_bins = np.minimum((rel * out_t).astype(np.int64), out_t - 1)
    a_bins = np.minimum(sl_adc[in_win].astype(np.int64) // ys, out_a - 1)
    weights = sl_cnt[in_win].astype(np.int64)

    flat = t_bins * out_a + a_bins
    acc = _parallel_bincount(flat, weights, out_t * out_a)

    overflow_mask = acc > 65535
    overflow_count = int(np.count_nonzero(overflow_mask))
    if overflow_count > 0:
        acc[overflow_mask] = 0 if zero_on_overflow else 65535

    grid_u16 = acc.astype(np.uint16).reshape(out_t, out_a)
    max_counts = int(grid_u16.max()) if grid_u16.size > 0 else 0

    return RebinnedWindow(
        grid_counts=grid_u16,
        out_t=out_t,
        out_a=out_a,
        times=times,
        adc_edges=adc_edges,
        max_counts=max_counts,
        overflow_count=overflow_count,
    )


def grid_to_rgba(grid_u16: np.ndarray, log_scale: bool, vmax_raw: float) -> np.ndarray:
    if grid_u16.size == 0:
        return np.zeros((1, 1, 4), dtype=np.uint8)

    lut = inferno_lut(256)
    hi = max(
        float(to_plot_array(np.array([vmax_raw], dtype=np.float64), log_scale)[0]), 1e-3
    )
    plot_vals = to_plot_array(grid_u16.astype(np.float64), log_scale)
    norm = np.clip(plot_vals / hi, 0.0, 1.0)
    idx = np.clip(np.rint(norm * 255.0).astype(np.int32), 0, 255)
    return lut[idx]
