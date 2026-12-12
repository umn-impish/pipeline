from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .constants import (
    CHANNEL_NAMES,
    DT_SEC,
    OVERFLOW_NAMES,
    YSCALE_SNAPS,
    format_utc,
)
from .dataset import (
    PacketDataset,
    RebinnedWindow,
    available_xscales,
    build_overview_grid,
    grid_to_rgba,
    nearest_snap,
    rebin_window_fast,
)
from .widgets import ColorbarWidget, MainSpectrogramView, MiniOverviewView


class TaskSignals(QObject):
    loaded = Signal(int, object, object)
    load_error = Signal(int, str)
    rebinned = Signal(int, object)


class FuncTask(QRunnable):
    def __init__(self, fn: Callable[[], None]) -> None:
        super().__init__()
        self._fn = fn
        self.setAutoDelete(True)

    @Slot()
    def run(self) -> None:
        self._fn()


@dataclass
class WindowState:
    win_start: float = 0.0
    win_end: float = 30.0
    span_sec: int = 30
    slider_pos: int = 0
    slider_dragging: bool = False


class InspectorWindow(QMainWindow):
    def __init__(self, initial_paths: Sequence[str]) -> None:
        super().__init__()
        self.setWindowTitle("IMPISH X-Ray Spectrogram Inspector")
        self.resize(1280, 820)

        self._pool = QThreadPool.globalInstance()
        self._signals = TaskSignals()
        self._signals.loaded.connect(self._on_loaded)
        self._signals.load_error.connect(self._on_load_error)
        self._signals.rebinned.connect(self._on_rebinned)

        start_dir = (
            Path(initial_paths[0]).resolve().parent if initial_paths else Path.cwd()
        )
        self._current_dir = start_dir
        self._files: List[Path] = []
        self._dataset: Optional[PacketDataset] = None
        self._overview_grid: Optional[np.ndarray] = None
        self._overview_cols = 1
        self._overview_rows = 1000

        self._win = WindowState()
        self._avail_xscales: List[int] = available_xscales(64)
        self._xscale_idx = 0
        self._yscale_idx = 0
        self._overflow_idx = 0
        self._log_scale = True
        self._vmax_frac = 1.0
        self._visible_max_counts = 1

        self._load_seq = 0
        self._rebin_seq = 0
        self._is_loading = False
        self._is_rebinning = False

        self._rebinned: Optional[RebinnedWindow] = None
        self._pending_main_bounds: Optional[Tuple[float, float, float, float]] = None

        self._build_ui()
        self._refresh_file_list(start_dir)
        if initial_paths:
            self._start_load([Path(p) for p in initial_paths])

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        left_frame = QFrame()
        left_frame.setFrameShape(QFrame.StyledPanel)
        left_frame.setMinimumWidth(220)
        left_frame.setMaximumWidth(340)
        left_layout = QVBoxLayout(left_frame)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.setSpacing(6)

        left_layout.addWidget(QLabel("<b>Files & Clumping</b>"))
        dir_row = QHBoxLayout()
        self._browse_btn = QPushButton("Browse...")
        self._browse_btn.clicked.connect(self._on_browse_clicked)
        self._dir_label = QLabel()
        self._dir_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        dir_row.addWidget(self._browse_btn)
        dir_row.addWidget(self._dir_label)
        left_layout.addLayout(dir_row)

        self._file_list = QListWidget()
        self._file_list.setSelectionMode(QListWidget.ExtendedSelection)
        left_layout.addWidget(self._file_list, stretch=1)

        btn_row = QHBoxLayout()
        self._load_sel_btn = QPushButton("Load / Clump Sel")
        self._load_sel_btn.clicked.connect(self._on_load_selected)
        self._clump_all_btn = QPushButton("Clump All")
        self._clump_all_btn.clicked.connect(self._on_clump_all)
        btn_row.addWidget(self._load_sel_btn)
        btn_row.addWidget(self._clump_all_btn)
        left_layout.addLayout(btn_row)

        self._status_label = QLabel("")
        self._status_label.setStyleSheet("color: #7dd3fc;")
        self._status_label.setWordWrap(True)
        left_layout.addWidget(self._status_label)

        root.addWidget(left_frame)

        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)

        mini_frame = QFrame()
        mini_frame.setFrameShape(QFrame.StyledPanel)
        mini_layout = QVBoxLayout(mini_frame)
        mini_layout.setContentsMargins(6, 4, 6, 4)
        mini_layout.setSpacing(4)
        mini_layout.addWidget(QLabel("Overview & Time Window Selector"))

        self._mini_view = MiniOverviewView()
        mini_layout.addWidget(self._mini_view)

        win_row = QHBoxLayout()
        win_row.addWidget(QLabel("Window Start:"))
        self._win_slider = QSlider(Qt.Horizontal)
        self._win_slider.setRange(0, 1000)
        self._win_slider.sliderPressed.connect(self._on_win_slider_pressed)
        self._win_slider.sliderReleased.connect(self._on_win_slider_released)
        self._win_slider.valueChanged.connect(self._on_win_slider_changed)
        win_row.addWidget(self._win_slider, stretch=1)

        win_row.addWidget(QLabel("Span (s):"))
        self._span_spin = QSpinBox()
        self._span_spin.setRange(1, 10_000_000)
        self._span_spin.valueChanged.connect(self._on_span_changed)
        win_row.addWidget(self._span_spin)
        mini_layout.addLayout(win_row)
        right_layout.addWidget(mini_frame)

        ctrl_frame = QFrame()
        ctrl_frame.setFrameShape(QFrame.StyledPanel)
        ctrl_layout = QVBoxLayout(ctrl_frame)
        ctrl_layout.setContentsMargins(6, 4, 6, 4)
        ctrl_layout.setSpacing(4)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        row1.addWidget(QLabel("Channel:"))
        self._channel_combo = QComboBox()
        self._channel_combo.addItems(CHANNEL_NAMES)
        self._channel_combo.currentIndexChanged.connect(self._on_channel_changed)
        row1.addWidget(self._channel_combo)

        self._xs_label = QLabel("Time xscale (    1,  0.03s):")
        self._xs_label.setStyleSheet("font-family: monospace;")
        row1.addWidget(self._xs_label)
        self._xs_slider = QSlider(Qt.Horizontal)
        self._xs_slider.setRange(0, 0)
        self._xs_slider.setFixedWidth(90)
        self._xs_slider.valueChanged.connect(self._on_xs_changed)
        row1.addWidget(self._xs_slider)

        self._ys_label = QLabel("ADC yscale (  1):")
        self._ys_label.setStyleSheet("font-family: monospace;")
        row1.addWidget(self._ys_label)
        self._ys_slider = QSlider(Qt.Horizontal)
        self._ys_slider.setRange(0, len(YSCALE_SNAPS) - 1)
        self._ys_slider.setFixedWidth(80)
        self._ys_slider.valueChanged.connect(self._on_ys_changed)
        row1.addWidget(self._ys_slider)

        self._log_cb = QCheckBox("Log")
        self._log_cb.setChecked(True)
        self._log_cb.toggled.connect(self._on_log_toggled)
        row1.addWidget(self._log_cb)

        self._reset_y_btn = QPushButton("Reset Y")
        self._reset_y_btn.clicked.connect(self._on_reset_y)
        row1.addWidget(self._reset_y_btn)

        self._reset_view_btn = QPushButton("Reset View")
        self._reset_view_btn.clicked.connect(self._on_reset_view)
        row1.addWidget(self._reset_view_btn)
        row1.addStretch(1)
        ctrl_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        row2.addWidget(QLabel("Max Counts (0..visible max):"))
        self._vmax_slider = QSlider(Qt.Horizontal)
        self._vmax_slider.setRange(0, 1000)
        self._vmax_slider.setValue(1000)
        self._vmax_slider.setFixedWidth(120)
        self._vmax_slider.valueChanged.connect(self._on_vmax_changed)
        row2.addWidget(self._vmax_slider)

        self._vmax_label = QLabel("1 / 1 ct")
        self._vmax_label.setStyleSheet("font-family: monospace;")
        row2.addWidget(self._vmax_label)

        row2.addWidget(QLabel("Overflow:"))
        self._overflow_combo = QComboBox()
        self._overflow_combo.addItems(OVERFLOW_NAMES)
        self._overflow_combo.currentIndexChanged.connect(self._on_overflow_changed)
        row2.addWidget(self._overflow_combo)

        self._cbar_on_release_cb = QCheckBox("Colorbar on release")
        self._cbar_on_release_cb.setChecked(True)
        self._cbar_on_release_cb.toggled.connect(self._on_cbar_release_toggled)
        row2.addWidget(self._cbar_on_release_cb)

        self._cancel_load_btn = QPushButton("Cancel Load")
        self._cancel_load_btn.setVisible(False)
        self._cancel_load_btn.clicked.connect(self._on_cancel_load)
        row2.addWidget(self._cancel_load_btn)

        self._banner_label = QLabel("IDLE")
        self._banner_label.setAlignment(Qt.AlignCenter)
        self._banner_label.setMinimumWidth(220)
        self._banner_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._banner_label.setFixedHeight(28)
        row2.addWidget(self._banner_label, stretch=1)
        ctrl_layout.addLayout(row2)

        right_layout.addWidget(ctrl_frame)

        plot_row = QHBoxLayout()
        plot_row.setSpacing(4)
        self._main_view = MainSpectrogramView()
        self._main_view.box_zoom_committed.connect(self._on_box_zoom_committed)
        self._main_view.view_x_changed.connect(self._on_main_x_changed)
        self._main_view.cursor_moved.connect(self._on_cursor_moved)
        self._main_view.reset_requested.connect(self._on_reset_view)
        plot_row.addWidget(self._main_view, stretch=1)

        self._colorbar = ColorbarWidget()
        self._colorbar.set_update_on_release(True)
        self._colorbar.scale_changed.connect(self._on_colorbar_scale_changed)
        plot_row.addWidget(self._colorbar)
        right_layout.addLayout(plot_row, stretch=1)

        self._cursor_label = QLabel("Cursor (t, y, z): --")
        self._cursor_label.setStyleSheet("font-family: monospace;")
        right_layout.addWidget(self._cursor_label)

        root.addLayout(right_layout, stretch=1)
        self._refresh_banner()

    def _refresh_banner(self) -> None:
        self._cancel_load_btn.setVisible(self._is_loading)
        if self._is_loading:
            self._banner_label.setText("LOADING FILES IN BACKGROUND...")
            self._banner_label.setStyleSheet(
                "background-color: #ffb703; color: #111111; font-weight: bold; "
                "border: 1px solid #fb8500; border-radius: 4px; padding: 1px 6px;"
            )
        elif self._is_rebinning:
            self._banner_label.setText("REBINNING IN BACKGROUND...")
            self._banner_label.setStyleSheet(
                "background-color: #fb8500; color: #111111; font-weight: bold; "
                "border: 1px solid #ffb703; border-radius: 4px; padding: 1px 6px;"
            )
        else:
            self._banner_label.setText("IDLE")
            self._banner_label.setStyleSheet(
                "background-color: #1e293b; color: #cbd5e1; font-weight: normal; "
                "border: 1px solid #334155; border-radius: 4px; padding: 1px 6px;"
            )

    def _refresh_file_list(self, directory: Path) -> None:
        self._current_dir = directory
        self._dir_label.setText(str(directory))
        self._dir_label.setToolTip(str(directory))
        self._file_list.clear()
        self._files.clear()

        try:
            entries = sorted(
                (
                    p
                    for p in directory.iterdir()
                    if p.is_file()
                    and (p.name.endswith(".bin2.bz2") or p.suffix in (".bz2", ".asdf"))
                ),
                key=lambda p: p.name,
            )
        except OSError as exc:
            self._status_label.setText(f"Cannot read directory: {exc}")
            return

        self._files = entries
        for p in entries:
            self._file_list.addItem(QListWidgetItem(p.name))

    def _on_browse_clicked(self) -> None:
        picked = QFileDialog.getExistingDirectory(
            self,
            "Select Folder",
            str(self._current_dir),
            options=(
                QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontUseNativeDialog
            ),
        )
        if picked:
            self._refresh_file_list(Path(picked))

    def _on_load_selected(self) -> None:
        rows = sorted({idx.row() for idx in self._file_list.selectedIndexes()})
        paths = [self._files[r] for r in rows if 0 <= r < len(self._files)]
        if paths:
            self._start_load(paths)

    def _on_clump_all(self) -> None:
        if self._files:
            self._start_load(list(self._files))

    def _on_cancel_load(self) -> None:
        if self._is_loading:
            self._load_seq += 1
            self._is_loading = False
            self._status_label.setText("Loading cancelled.")
            self._refresh_banner()

    def _start_load(self, paths: List[Path]) -> None:
        self._load_seq += 1
        seq = self._load_seq
        ch = self._channel_combo.currentIndex()
        self._is_loading = True
        self._status_label.setText(f"Loading {len(paths)} file(s)...")
        self._refresh_banner()

        paths_copy = list(paths)
        signals = self._signals

        def work() -> None:
            try:
                ds = PacketDataset.from_files(paths_copy)
                ov_grid, ov_c, ov_r = build_overview_grid(ds, ch)
                signals.loaded.emit(seq, ds, (ov_grid, ov_c, ov_r))
            except Exception as exc:
                signals.load_error.emit(seq, str(exc))

        self._pool.start(FuncTask(work))

    @Slot(int, object, object)
    def _on_loaded(
        self, seq: int, ds: PacketDataset, ov_tuple: Tuple[np.ndarray, int, int]
    ) -> None:
        if seq != self._load_seq:
            return
        self._is_loading = False
        self._dataset = ds
        ov_grid, ov_c, ov_r = ov_tuple
        self._overview_grid = ov_grid
        self._overview_cols = ov_c
        self._overview_rows = ov_r
        self._status_label.setText(f"Loaded {ds.label}")

        t_min = float(ds.time_edges_unix[0])
        t_max = float(ds.time_edges_unix[-1])
        self._main_view.set_dataset_bounds(t_min, t_max)
        self._rebuild_mini_texture()
        self._reset_default_view()
        self._refresh_banner()

    @Slot(int, str)
    def _on_load_error(self, seq: int, message: str) -> None:
        if seq != self._load_seq:
            return
        self._is_loading = False
        self._status_label.setText(message)
        self._refresh_banner()

    def _current_xscale(self) -> int:
        if not self._avail_xscales:
            return 1
        idx = int(np.clip(self._xscale_idx, 0, len(self._avail_xscales) - 1))
        return self._avail_xscales[idx]

    def _current_yscale(self) -> int:
        idx = int(np.clip(self._yscale_idx, 0, len(YSCALE_SNAPS) - 1))
        return YSCALE_SNAPS[idx]

    def _request_rebin(
        self, apply_bounds: Optional[Tuple[float, float, float, float]] = None
    ) -> None:
        ds = self._dataset
        if ds is None:
            return
        t0 = min(self._win.win_start, self._win.win_end)
        t1 = max(self._win.win_end, t0 + DT_SEC)
        win_bins = max(1, int(np.ceil((t1 - t0) / DT_SEC)))
        allowed_xs = available_xscales(max(1, win_bins // 4))
        snapped_xs = nearest_snap(self._current_xscale(), allowed_xs)

        self._avail_xscales = allowed_xs
        self._xscale_idx = allowed_xs.index(snapped_xs)
        self._xs_slider.blockSignals(True)
        self._xs_slider.setRange(0, max(0, len(allowed_xs) - 1))
        self._xs_slider.setValue(self._xscale_idx)
        self._xs_slider.blockSignals(False)

        ys = self._current_yscale()
        dt_sec = snapped_xs * DT_SEC
        dt_str = f"{dt_sec:.2f}s" if dt_sec < 60.0 else f"{dt_sec / 60.0:.1f}m"
        self._xs_label.setText(f"Time xscale ({snapped_xs:5d}, {dt_str:>6s}):")
        self._ys_label.setText(f"ADC yscale ({ys:3d}):")

        zero_over = self._overflow_combo.currentIndex() == 1
        ch = self._channel_combo.currentIndex()

        self._pending_main_bounds = apply_bounds
        self._rebin_seq += 1
        seq = self._rebin_seq
        self._is_rebinning = True
        self._refresh_banner()

        signals = self._signals

        def work() -> None:
            res = rebin_window_fast(ds, ch, t0, t1, snapped_xs, ys, zero_over)
            signals.rebinned.emit(seq, res)

        self._pool.start(FuncTask(work))

    @Slot(int, object)
    def _on_rebinned(self, seq: int, res: RebinnedWindow) -> None:
        if seq != self._rebin_seq:
            return
        self._is_rebinning = False
        self._rebinned = res
        self._visible_max_counts = max(1, res.max_counts)
        self._update_vmax_label()

        rgba = grid_to_rgba(
            res.grid_counts,
            self._log_scale,
            self._vmax_frac * self._visible_max_counts,
        )
        x0 = float(res.times[0])
        x1 = float(res.times[-1])
        y0 = float(res.adc_edges[0])
        y1 = float(res.adc_edges[-1])

        bounds = self._pending_main_bounds
        self._pending_main_bounds = None
        self._main_view.set_spectrogram(rgba, x0, x1, y0, y1, apply_bounds=bounds)
        self._colorbar.set_state(
            self._vmax_frac, self._visible_max_counts, self._log_scale
        )
        if bounds is not None:
            self._mini_view.update_indicator(bounds[0], bounds[1])
        self._refresh_banner()

    def _rebuild_mini_texture(self) -> None:
        if self._dataset is None or self._overview_grid is None:
            return
        t_min = float(self._dataset.time_edges_unix[0])
        t_max = float(self._dataset.time_edges_unix[-1])
        hi_raw = (
            float(self._overview_grid.max()) if self._overview_grid.size > 0 else 1.0
        )
        rgba = grid_to_rgba(self._overview_grid, self._log_scale, max(1.0, hi_raw))
        self._mini_view.set_overview(rgba, t_min, t_max)

    def _reset_default_view(self) -> None:
        ds = self._dataset
        if ds is None:
            return
        t_min = float(ds.time_edges_unix[0])
        t_max = float(ds.time_edges_unix[-1])
        total_span = max(t_max - t_min, 1.0)
        span_bins = max(1, int(np.ceil(total_span / DT_SEC)))

        self._avail_xscales = available_xscales(max(1, span_bins // 4))
        self._xscale_idx = 0
        self._yscale_idx = 0
        self._ys_slider.blockSignals(True)
        self._ys_slider.setValue(0)
        self._ys_slider.blockSignals(False)

        self._win.win_start = t_min
        self._win.win_end = t_max
        self._win.span_sec = max(1, int(round(total_span)))
        self._win.slider_pos = 0
        self._sync_win_widgets()

        full_y1 = float(ds.n_adc)
        self._mini_view.update_indicator(t_min, t_max)
        self._request_rebin(apply_bounds=(t_min, t_max, 0.0, full_y1))

    def _sync_win_widgets(self) -> None:
        if self._dataset is None:
            return
        t_min = float(self._dataset.time_edges_unix[0])
        t_max = float(self._dataset.time_edges_unix[-1])
        max_span = max(1, int(np.ceil(t_max - t_min)))
        self._span_spin.blockSignals(True)
        self._span_spin.setRange(1, max_span)
        self._span_spin.setValue(int(np.clip(self._win.span_sec, 1, max_span)))
        self._span_spin.blockSignals(False)

        self._win_slider.blockSignals(True)
        self._win_slider.setValue(int(np.clip(self._win.slider_pos, 0, 1000)))
        self._win_slider.blockSignals(False)

    def _sync_slider_from_window(self) -> None:
        if self._dataset is None:
            return
        t_min = float(self._dataset.time_edges_unix[0])
        t_max = float(self._dataset.time_edges_unix[-1])
        span = max(self._win.win_end - self._win.win_start, 1e-6)
        self._win.span_sec = max(1, int(round(span)))
        max_start = max(t_max - span, t_min)
        frac = (
            0.0
            if max_start <= t_min
            else float(
                np.clip((self._win.win_start - t_min) / (max_start - t_min), 0.0, 1.0)
            )
        )
        self._win.slider_pos = int(round(frac * 1000.0))
        self._sync_win_widgets()

    def _on_win_slider_pressed(self) -> None:
        self._win.slider_dragging = True

    def _on_win_slider_released(self) -> None:
        self._win.slider_dragging = False
        self._apply_window_from_slider(commit_rebin=True)

    def _on_win_slider_changed(self, value: int) -> None:
        self._win.slider_pos = value
        self._apply_window_from_slider(commit_rebin=not self._win.slider_dragging)

    def _apply_window_from_slider(self, commit_rebin: bool) -> None:
        if self._dataset is None:
            return
        t_min = float(self._dataset.time_edges_unix[0])
        t_max = float(self._dataset.time_edges_unix[-1])
        span = max(float(self._span_spin.value()), 1.0)
        max_start = max(t_max - span, t_min)
        frac = float(np.clip(self._win.slider_pos / 1000.0, 0.0, 1.0))
        w0 = t_min + frac * (max_start - t_min)
        w1 = min(w0 + span, t_max)
        self._win.win_start = w0
        self._win.win_end = w1
        self._mini_view.update_indicator(w0, w1)
        if commit_rebin:
            yr = self._main_view.viewRange()[1]
            self._request_rebin(apply_bounds=(w0, w1, yr[0], yr[1]))

    def _on_span_changed(self, val: int) -> None:
        if self._dataset is None:
            return
        t_min = float(self._dataset.time_edges_unix[0])
        t_max = float(self._dataset.time_edges_unix[-1])
        span = float(max(1, val))
        w0 = float(np.clip(self._win.win_start, t_min, max(t_min, t_max - span)))
        w1 = min(w0 + span, t_max)
        self._win.win_start = w0
        self._win.win_end = w1
        self._win.span_sec = int(val)
        self._mini_view.update_indicator(w0, w1)
        yr = self._main_view.viewRange()[1]
        self._request_rebin(apply_bounds=(w0, w1, yr[0], yr[1]))

    @Slot(float, float, float, float)
    def _on_box_zoom_committed(
        self, sx0: float, sx1: float, sy0: float, sy1: float
    ) -> None:
        if (
            self._dataset is not None
            and abs(sx0 - self._win.win_start) < 1e-9
            and abs(sx1 - self._win.win_end) < 1e-9
        ):
            self._main_view.set_view_range(sx0, sx1, sy0, sy1)
            return
        self._win.win_start = sx0
        self._win.win_end = sx1
        self._sync_slider_from_window()
        self._mini_view.update_indicator(sx0, sx1)
        self._request_rebin(apply_bounds=(sx0, sx1, sy0, sy1))

    @Slot(float, float)
    def _on_main_x_changed(self, x0: float, x1: float) -> None:
        if self._win.slider_dragging:
            return
        self._win.win_start = x0
        self._win.win_end = x1
        self._sync_slider_from_window()
        self._mini_view.update_indicator(x0, x1)
        self._request_rebin(apply_bounds=None)

    def _on_reset_y(self) -> None:
        if self._dataset is None:
            return
        xr = self._main_view.viewRange()[0]
        self._main_view.set_view_range(xr[0], xr[1], 0.0, float(self._dataset.n_adc))

    def _on_reset_view(self) -> None:
        self._reset_default_view()

    def _on_channel_changed(self, idx: int) -> None:
        if self._dataset is not None:
            self._overview_grid, self._overview_cols, self._overview_rows = (
                build_overview_grid(self._dataset, idx)
            )
            self._rebuild_mini_texture()
        self._request_rebin(apply_bounds=None)

    def _on_xs_changed(self, idx: int) -> None:
        self._xscale_idx = idx
        self._request_rebin(apply_bounds=None)

    def _on_ys_changed(self, idx: int) -> None:
        self._yscale_idx = idx
        self._request_rebin(apply_bounds=None)

    def _on_log_toggled(self, checked: bool) -> None:
        self._log_scale = checked
        self._rebuild_mini_texture()
        self._refresh_main_colormap()

    def _on_overflow_changed(self, _idx: int) -> None:
        self._request_rebin(apply_bounds=None)

    def _on_cbar_release_toggled(self, checked: bool) -> None:
        self._colorbar.set_update_on_release(checked)

    def _on_vmax_changed(self, val: int) -> None:
        self._vmax_frac = float(np.clip(val / 1000.0, 0.0, 1.0))
        self._update_vmax_label()
        self._refresh_main_colormap()

    def _on_colorbar_scale_changed(self, frac: float) -> None:
        self._vmax_frac = float(np.clip(frac, 0.0, 1.0))
        self._vmax_slider.blockSignals(True)
        self._vmax_slider.setValue(int(round(self._vmax_frac * 1000.0)))
        self._vmax_slider.blockSignals(False)
        self._update_vmax_label()
        self._refresh_main_colormap()

    def _update_vmax_label(self) -> None:
        chosen = int(round(self._vmax_frac * self._visible_max_counts))
        self._vmax_label.setText(f"{chosen} / {self._visible_max_counts} ct")

    def _refresh_main_colormap(self) -> None:
        res = self._rebinned
        if res is None:
            return
        rgba = grid_to_rgba(
            res.grid_counts,
            self._log_scale,
            self._vmax_frac * self._visible_max_counts,
        )
        x0 = float(res.times[0])
        x1 = float(res.times[-1])
        y0 = float(res.adc_edges[0])
        y1 = float(res.adc_edges[-1])
        self._main_view.set_spectrogram(rgba, x0, x1, y0, y1, apply_bounds=None)
        self._colorbar.set_state(
            self._vmax_frac, self._visible_max_counts, self._log_scale
        )

    @Slot(float, float, bool)
    def _on_cursor_moved(self, t_val: float, y_val: float, inside: bool) -> None:
        res = self._rebinned
        if not inside or res is None or res.grid_counts.size == 0:
            self._cursor_label.setText("Cursor (t, y, z): --")
            return

        tx = int(np.searchsorted(res.times, t_val, side="right")) - 1
        ay = int(np.searchsorted(res.adc_edges, y_val, side="right")) - 1
        if 0 <= tx < res.out_t and 0 <= ay < res.out_a:
            z = int(res.grid_counts[tx, ay])
        else:
            z = 0
        xs = self._current_xscale()
        ys = self._current_yscale()
        self._cursor_label.setText(
            f"Cursor (t={format_utc(t_val)}, y={y_val:.1f} ADC, z={z} ct) "
            f"[xs={xs}, ys={ys}, ov={res.overflow_count}]"
        )
