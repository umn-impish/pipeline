import os
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import matplotlib.dates as mdates
import matplotlib.style as mplstyle
import numpy as np
import pyqtgraph as pg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import FuncNorm, ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.patches import Rectangle
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from .constants import DT_SEC, MINI_Y_MAX, MINI_Y_MIN, format_utc_short
from .dataset import inferno_lut


def _impish_inferno_cmap() -> ListedColormap:
    lut = inferno_lut(256)[:, :3].astype(np.float64) / 255.0
    return ListedColormap(lut, name="impish_inferno")


def _log1p_forward(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(x, 0.0))


def _log1p_inverse(y: np.ndarray) -> np.ndarray:
    return np.expm1(np.maximum(y, 0.0))


class _UnixDateLocator(mdates.AutoDateLocator):
    def __call__(self):
        vmin, vmax = self.axis.get_view_interval()
        return self.tick_values(vmin, vmax)

    def tick_values(self, vmin: float, vmax: float):
        dmin = mdates.num2date(vmin / 86400.0)
        dmax = mdates.num2date(vmax / 86400.0)
        return [v * 86400.0 for v in super().tick_values(dmin, dmax)]


class _UnixConciseDateFormatter(mdates.ConciseDateFormatter):
    def format_ticks(self, values):
        return super().format_ticks([v / 86400.0 for v in values])


class UtcAxisItem(pg.AxisItem):
    def __init__(self, orientation: str, **kwargs) -> None:
        super().__init__(orientation, **kwargs)
        self.enableAutoSIPrefix(False)

    def tickStrings(
        self, values: List[float], scale: float, spacing: float
    ) -> List[str]:
        show_subsec = spacing < 1.0
        return [format_utc_short(v, show_subsec=show_subsec) for v in values]


class ColorbarWidget(QWidget):
    scale_changed = Signal(float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._frac = 1.0
        self._max_counts = 1
        self._log_scale = True
        self._dragging = False
        self._update_on_release = False
        self._cmap = _impish_inferno_cmap()
        self._last_drawn: Optional[Tuple[float, int, bool]] = None
        self._emit_timer = QTimer(self)
        self._emit_timer.setSingleShot(True)
        self._emit_timer.setInterval(25)
        self._emit_timer.timeout.connect(self._flush_scale_changed)

        self.setFixedWidth(84)
        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)

        self._fig = Figure(facecolor="#090c14", dpi=100)
        self._canvas = FigureCanvasQTAgg(self._fig)
        self._canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._cax = self._fig.add_axes([0.18, 0.06, 0.28, 0.80])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._canvas)

        init_norm = FuncNorm((_log1p_forward, _log1p_inverse), vmin=0.0, vmax=1.0)
        self._cbar = ColorbarBase(
            self._cax, cmap=self._cmap, norm=init_norm, orientation="vertical"
        )
        self._cbar.outline.set_edgecolor("#ffffff")
        self._cbar.outline.set_linewidth(1.0)
        self._cax.tick_params(colors="#e2e8f0", labelsize=7, length=3, pad=2)
        self._title_obj = self._cax.set_title(
            "Scale\n1/1",
            color="#e2e8f0",
            fontsize=8,
            loc="left",
            pad=6,
        )

        self._canvas.mpl_connect("button_press_event", self._on_mpl_press)
        self._canvas.mpl_connect("motion_notify_event", self._on_mpl_motion)
        self._canvas.mpl_connect("button_release_event", self._on_mpl_release)

        self._redraw_colorbar()

    def set_update_on_release(self, enabled: bool) -> None:
        self._update_on_release = bool(enabled)

    def set_state(self, frac: float, max_counts: int, log_scale: bool) -> None:
        self._frac = float(np.clip(frac, 0.0, 1.0))
        self._max_counts = max(1, int(max_counts))
        self._log_scale = bool(log_scale)
        self._redraw_colorbar()

    def _redraw_colorbar(self) -> None:
        state = (round(self._frac, 4), self._max_counts, self._log_scale)
        if state == self._last_drawn:
            return
        prev_log = self._last_drawn[2] if self._last_drawn is not None else None
        self._last_drawn = state

        chosen = max(1, int(round(self._frac * self._max_counts)))
        if prev_log != self._log_scale:
            norm = (
                FuncNorm((_log1p_forward, _log1p_inverse), vmin=0.0, vmax=float(chosen))
                if self._log_scale
                else Normalize(vmin=0.0, vmax=float(chosen))
            )
            self._cbar.mappable.set_norm(norm)
        else:
            self._cbar.mappable.norm.vmax = float(chosen)
            self._cbar.update_ticks()

        self._title_obj.set_text(
            f"Scale\n{int(round(self._frac * self._max_counts))}/{self._max_counts}"
        )
        self._canvas.draw_idle()

    def _flush_scale_changed(self) -> None:
        self.scale_changed.emit(self._frac)

    def _update_from_canvas_y(self, y_px: float, immediate: bool = False) -> None:
        bbox = self._cax.get_window_extent()
        if bbox.height <= 1.0:
            return
        frac = float(np.clip((y_px - bbox.y0) / bbox.height, 0.0, 1.0))
        self._frac = frac
        self._redraw_colorbar()
        if self._update_on_release and not immediate:
            return
        if immediate:
            self._emit_timer.stop()
            self.scale_changed.emit(self._frac)
        elif not self._emit_timer.isActive():
            self._emit_timer.start()

    def _on_mpl_press(self, event) -> None:
        if event.button == 1:
            self._dragging = True
            self._update_from_canvas_y(
                float(event.y), immediate=not self._update_on_release
            )

    def _on_mpl_motion(self, event) -> None:
        if self._dragging:
            self._update_from_canvas_y(float(event.y), immediate=False)

    def _on_mpl_release(self, event) -> None:
        if event.button == 1 and self._dragging:
            self._dragging = False
            self._update_from_canvas_y(float(event.y), immediate=True)


class MainSpectrogramView(QWidget):
    box_zoom_committed = Signal(float, float, float, float)
    view_x_changed = Signal(float, float)
    cursor_moved = Signal(float, float, bool)
    reset_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        style_path = Path(__file__).with_name("nice.mplstyle")
        with mplstyle.context(style_path):
            self._fig = Figure(facecolor="#090c14", dpi=100)
            self._canvas = FigureCanvasQTAgg(self._fig)
            self._canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self._canvas.setFocusPolicy(Qt.StrongFocus)

            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(self._canvas)

            self._ax = self._fig.add_subplot(111)
            self._style_axes()

        self._img: Optional[AxesImage] = None
        self._bg = None
        self._vline = self._ax.axvline(
            0.0, color="#ffffff", linewidth=1.0, visible=False, animated=True
        )
        self._hline = self._ax.axhline(
            0.0, color="#ffffff", linewidth=1.0, visible=False, animated=True
        )

        self._sel_rect = Rectangle(
            (0.0, 0.0),
            0.0,
            0.0,
            linewidth=1.4,
            edgecolor="#82cdff",
            facecolor=(120 / 255.0, 190 / 255.0, 255 / 255.0, 32 / 255.0),
            visible=False,
            animated=True,
            zorder=10,
        )
        self._ax.add_patch(self._sel_rect)

        self._selecting = False
        self._start_pt: Optional[Tuple[float, float]] = None
        self._held_key: Optional[str] = None
        self._t_min = 0.0
        self._t_max = 1.0
        self._x_range = (0.0, 1.0)
        self._y_range = (0.0, 1000.0)

        self._canvas.mpl_connect("draw_event", self._on_mpl_draw)
        self._canvas.mpl_connect("button_press_event", self._on_mpl_press)
        self._canvas.mpl_connect("motion_notify_event", self._on_mpl_motion)
        self._canvas.mpl_connect("button_release_event", self._on_mpl_release)
        self._canvas.mpl_connect("scroll_event", self._on_mpl_scroll)
        self._canvas.mpl_connect("key_press_event", self._on_mpl_key_press)
        self._canvas.mpl_connect("key_release_event", self._on_mpl_key_release)
        self._canvas.mpl_connect("axes_enter_event", self._on_mpl_axes_enter)
        self._canvas.mpl_connect("axes_leave_event", self._on_mpl_axes_leave)

    def _style_axes(self) -> None:
        self._ax.set_facecolor("#090c14")
        self._ax.set_xlabel("Time (UTC)", color="#e2e8f0")
        self._ax.set_ylabel("ADC Channel", color="#e2e8f0")
        self._ax.tick_params(which="both", colors="#cbd5e1")
        for spine in self._ax.spines.values():
            spine.set_color("#475569")
        self._ax.grid(True, color="#94a3b8", alpha=0.2, linewidth=0.6)
        locator = _UnixDateLocator()
        formatter = _UnixConciseDateFormatter(locator)
        self._ax.xaxis.set_major_locator(locator)
        self._ax.xaxis.set_major_formatter(formatter)
        self._ax.xaxis.get_offset_text().set_color("#cbd5e1")

    def set_dataset_bounds(self, t_min: float, t_max: float) -> None:
        self._t_min = t_min
        self._t_max = max(t_max, t_min + DT_SEC)

    def viewRange(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return (self._x_range, self._y_range)

    def set_spectrogram(
        self,
        rgba: np.ndarray,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        apply_bounds: Optional[Tuple[float, float, float, float]] = None,
    ) -> None:
        rgba_yx = np.swapaxes(rgba, 0, 1)
        x1_safe = max(x1, x0 + 1e-3)
        y1_safe = max(y1, y0 + 1.0)
        extent = (x0, x1_safe, y0, y1_safe)

        if self._img is None:
            self._img = self._ax.imshow(
                rgba_yx,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                extent=extent,
            )
        else:
            self._img.set_data(rgba_yx)
            self._img.set_extent(extent)

        if apply_bounds is not None:
            bx0, bx1, by0, by1 = apply_bounds
            self._apply_limits(bx0, bx1, by0, by1)
        else:
            self._bg = None
            self._canvas.draw_idle()

    def set_view_range(self, x0: float, x1: float, y0: float, y1: float) -> None:
        self._apply_limits(x0, x1, y0, y1)

    def _apply_limits(self, x0: float, x1: float, y0: float, y1: float) -> None:
        x1_safe = max(x1, x0 + 1e-6)
        y1_safe = max(y1, y0 + 1e-3)
        self._x_range = (float(x0), float(x1_safe))
        self._y_range = (float(y0), float(y1_safe))
        self._ax.set_xlim(x0, x1_safe)
        self._ax.set_ylim(y0, y1_safe)
        self._bg = None
        self._canvas.draw_idle()

    def _on_mpl_draw(self, _event) -> None:
        self._bg = self._canvas.copy_from_bbox(self._ax.bbox)
        self._draw_animated_artists()

    def _draw_animated_artists(self) -> None:
        if self._vline.get_visible():
            self._ax.draw_artist(self._vline)
        if self._hline.get_visible():
            self._ax.draw_artist(self._hline)
        if self._sel_rect.get_visible():
            self._ax.draw_artist(self._sel_rect)

    def _blit_overlay(self) -> None:
        if self._bg is None:
            self._canvas.draw_idle()
            return
        self._canvas.restore_region(self._bg)
        self._draw_animated_artists()
        self._canvas.blit(self._ax.bbox)

    def _clamp_event_to_axes(self, event) -> Optional[Tuple[float, float]]:
        if event.xdata is not None and event.ydata is not None:
            x = float(np.clip(event.xdata, self._x_range[0], self._x_range[1]))
            y = float(np.clip(event.ydata, self._y_range[0], self._y_range[1]))
            return (x, y)
        try:
            inv = self._ax.transData.inverted()
            dx, dy = inv.transform((event.x, event.y))
        except Exception:
            return None
        x = float(np.clip(dx, self._x_range[0], self._x_range[1]))
        y = float(np.clip(dy, self._y_range[0], self._y_range[1]))
        return (x, y)

    def _selection_bounds(
        self, start_pt: Tuple[float, float], end_pt: Tuple[float, float]
    ) -> Tuple[float, float, float, float]:
        if self._held_key == "x":
            x0 = min(start_pt[0], end_pt[0])
            x1 = max(start_pt[0], end_pt[0])
            y0, y1 = self._y_range
        elif self._held_key == "y":
            x0, x1 = self._x_range
            y0 = min(start_pt[1], end_pt[1])
            y1 = max(start_pt[1], end_pt[1])
        else:
            x0 = min(start_pt[0], end_pt[0])
            x1 = max(start_pt[0], end_pt[0])
            y0 = min(start_pt[1], end_pt[1])
            y1 = max(start_pt[1], end_pt[1])
        return (x0, y0, x1, y1)

    def _on_mpl_press(self, event) -> None:
        if (
            event.button == 1
            and event.inaxes is self._ax
            and event.xdata is not None
            and event.ydata is not None
        ):
            self._canvas.setFocus(Qt.MouseFocusReason)
            pt = (float(event.xdata), float(event.ydata))
            self._selecting = True
            self._start_pt = pt
            x0, y0, x1, y1 = self._selection_bounds(pt, pt)
            self._sel_rect.set_xy((x0, y0))
            self._sel_rect.set_width(x1 - x0)
            self._sel_rect.set_height(y1 - y0)
            self._sel_rect.set_visible(True)
            self._blit_overlay()

    def _on_mpl_motion(self, event) -> None:
        needs_blit = False
        if self._selecting and self._start_pt is not None:
            pt = self._clamp_event_to_axes(event)
            if pt is not None:
                x0, y0, x1, y1 = self._selection_bounds(self._start_pt, pt)
                self._sel_rect.set_xy((x0, y0))
                self._sel_rect.set_width(x1 - x0)
                self._sel_rect.set_height(y1 - y0)
                needs_blit = True

        if (
            event.inaxes is self._ax
            and event.xdata is not None
            and event.ydata is not None
        ):
            self._vline.set_xdata([float(event.xdata), float(event.xdata)])
            self._hline.set_ydata([float(event.ydata), float(event.ydata)])
            self._vline.set_visible(True)
            self._hline.set_visible(True)
            needs_blit = True
            self.cursor_moved.emit(float(event.xdata), float(event.ydata), True)
        elif not self._selecting:
            if self._vline.get_visible() or self._hline.get_visible():
                self._vline.set_visible(False)
                self._hline.set_visible(False)
                needs_blit = True
            self.cursor_moved.emit(0.0, 0.0, False)

        if needs_blit:
            self._blit_overlay()

    def _on_mpl_release(self, event) -> None:
        if event.button == 1 and self._selecting:
            end_pt = self._clamp_event_to_axes(event) or self._start_pt
            start_pt = self._start_pt or end_pt
            self._selecting = False
            self._start_pt = None
            self._sel_rect.set_visible(False)
            self._blit_overlay()

            if start_pt is None or end_pt is None:
                return
            rx0, ry0, rx1, ry1 = self._selection_bounds(start_pt, end_pt)
            sx0 = float(np.clip(rx0, self._t_min, self._t_max))
            sx1 = float(np.clip(rx1, self._t_min, self._t_max))
            sy0 = ry0
            sy1 = ry1
            if (sx1 - sx0) > DT_SEC and (sy1 - sy0) > 1e-3:
                self.box_zoom_committed.emit(sx0, sx1, sy0, sy1)

    def _on_mpl_scroll(self, event) -> None:
        if event.inaxes is not self._ax:
            return
        if event.button == "up":
            factor = 0.8
        elif event.button == "down":
            factor = 1.25
        else:
            return
        xr, yr = self._x_range, self._y_range
        cx = 0.5 * (xr[0] + xr[1])
        half_w = max(DT_SEC * 0.5, 0.5 * (xr[1] - xr[0]) * factor)
        nx0 = float(
            np.clip(cx - half_w, self._t_min, max(self._t_min, self._t_max - DT_SEC))
        )
        nx1 = float(np.clip(cx + half_w, min(self._t_max, nx0 + DT_SEC), self._t_max))
        self.set_view_range(nx0, nx1, yr[0], yr[1])
        self.view_x_changed.emit(nx0, nx1)

    def _on_mpl_key_press(self, event) -> None:
        key = (event.key or "").lower()
        if key == "h":
            self.reset_requested.emit()
        elif key in ("x", "y"):
            self._held_key = key

    def _on_mpl_key_release(self, event) -> None:
        key = (event.key or "").lower()
        if key == self._held_key:
            self._held_key = None

    def _on_mpl_axes_enter(self, _event) -> None:
        self._canvas.setFocus(Qt.MouseFocusReason)

    def _on_mpl_axes_leave(self, _event) -> None:
        if not self._selecting:
            self._held_key = None
        if self._vline.get_visible() or self._hline.get_visible():
            self._vline.set_visible(False)
            self._hline.set_visible(False)
            self._blit_overlay()
        self.cursor_moved.emit(0.0, 0.0, False)


class MiniOverviewView(pg.PlotWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(
            parent,
            axisItems={"bottom": UtcAxisItem("bottom"), "left": pg.AxisItem("left")},
        )
        self.setFixedHeight(112)
        self.setBackground("#090c14")
        self.setLabel("bottom", "Time (UTC)")
        self.setLabel("left", "ADC")
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)
        self.hideButtons()

        self._img_item = pg.ImageItem()
        self._img_item.setOpts(axisOrder="col-major")
        self.addItem(self._img_item)

        self._region_rect = pg.Qt.QtWidgets.QGraphicsRectItem()
        self._region_rect.setPen(pg.mkPen(color="#6ebeff", width=1.2))
        self._region_rect.setBrush(pg.mkBrush(80, 160, 255, 55))
        self.addItem(self._region_rect, ignoreBounds=True)

        self._left_line = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen("#78c8ff", width=2.0)
        )
        self._right_line = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen("#78c8ff", width=2.0)
        )
        self.addItem(self._left_line, ignoreBounds=True)
        self.addItem(self._right_line, ignoreBounds=True)

        self._t_min = 0.0
        self._t_max = 1.0

    def set_overview(self, rgba: np.ndarray, t_min: float, t_max: float) -> None:
        self._t_min = t_min
        self._t_max = max(t_max, t_min + DT_SEC)
        self._img_item.setImage(rgba, autoLevels=False)
        self._img_item.setRect(
            QRectF(
                self._t_min,
                MINI_Y_MIN,
                self._t_max - self._t_min,
                MINI_Y_MAX - MINI_Y_MIN,
            )
        )
        self.setRange(
            xRange=(self._t_min, self._t_max),
            yRange=(MINI_Y_MIN, MINI_Y_MAX),
            padding=0.0,
        )

    def update_indicator(self, x0: float, x1: float) -> None:
        w0 = float(np.clip(min(x0, x1), self._t_min, self._t_max))
        w1 = float(np.clip(max(x0, x1), w0, self._t_max))
        self._region_rect.setRect(
            QRectF(w0, MINI_Y_MIN, max(w1 - w0, 1e-6), MINI_Y_MAX - MINI_Y_MIN)
        )
        self._left_line.setPos(w0)
        self._right_line.setPos(w1)
