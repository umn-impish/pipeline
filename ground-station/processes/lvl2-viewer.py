import datetime as dt
import glob
import os
from pathlib import Path

import numpy as np
from bokeh.io import curdoc
from bokeh.layouts import column, gridplot, row
from bokeh.models import (
    Button,
    ColorBar,
    ColumnDataSource,
    CrosshairTool,
    Div,
    HoverTool,
    LinearColorMapper,
    Range1d,
    RangeTool,
    Select,
    Span,
    TextInput,
)
from bokeh.plotting import figure

from pipeline.level2 import Level2

DATA_DIR = "./level2/"
CHANNEL_KEYS = [0, 1, 2, 3]
DEFAULT_XSCALE = 100
DEFAULT_YSCALE = 10


def get_asdf_files(directory):
    return list(reversed(sorted(glob.glob(os.path.join(directory, "*.asdf")))))


RAW_CACHE = {
    "filepath": None,
    "level2": None,
}


def load_level2_to_memory(filepath: str) -> Level2:
    """Instantiates and caches a Level2 loader only when the selected file changes."""
    if RAW_CACHE["filepath"] == filepath and RAW_CACHE["level2"] is not None:
        return RAW_CACHE["level2"]

    if RAW_CACHE["level2"] is not None:
        try:
            RAW_CACHE["level2"].af.close()
        except Exception:
            pass

    lvl2 = Level2(Path(filepath))
    RAW_CACHE["filepath"] = filepath
    RAW_CACHE["level2"] = lvl2
    return lvl2


def bin_cached_spectrograms(filepath, xscale=DEFAULT_XSCALE, yscale=DEFAULT_YSCALE):
    """Uses Level2.rebin() on the cached instance and converts sparse matrices to dense 2D arrays."""
    lvl2 = load_level2_to_memory(filepath)

    xscale = max(1, int(xscale))
    yscale = max(1, int(yscale))

    rebinned_counts, time_edges, energy_edges = lvl2.rebin(xscale, yscale)

    time_axis = (
        time_edges.datetime if hasattr(time_edges, "datetime") else np.asarray(time_edges)
    )

    if hasattr(energy_edges, "value"):
        energy_axis = np.asarray(energy_edges.value)
        energy_unit = str(energy_edges.unit)
    else:
        energy_axis = np.asarray(energy_edges)
        energy_unit = ""

    n_energy_bins = len(energy_axis) - 1
    specs = {}
    for det in CHANNEL_KEYS:
        dense = rebinned_counts[det].toarray()
        if dense.shape[0] != n_energy_bins and dense.shape[1] == n_energy_bins:
            dense = dense.T
        specs[det] = dense

    return specs, time_axis, energy_axis, energy_unit


def get_time_bounds(time_arr):
    t_start = time_arr[0]
    t_end = time_arr[-1]
    span = t_end - t_start

    if isinstance(span, (dt.timedelta, np.timedelta64)):
        total_ms = (
            span.total_seconds() * 1000.0
            if isinstance(span, dt.timedelta)
            else float(span / np.timedelta64(1, "ms"))
        )
        zoom_end = t_start + dt.timedelta(milliseconds=total_ms * 0.05)
        return t_start, t_end, total_ms, zoom_end
    else:
        return t_start, t_end, float(span), t_start + float(span) * 0.05


# --- 2. Initialize Data & Sources ---
available_files = get_asdf_files(DATA_DIR)
initial_file = available_files[0]
specs_dict, time_arr, energy_arr, energy_unit = bin_cached_spectrograms(
    initial_file, xscale=DEFAULT_XSCALE, yscale=DEFAULT_YSCALE
)

unit_suffix = f" ({energy_unit})" if energy_unit else ""
detail_y_label = f"Energy{unit_suffix}"
overview_y_label = f"Energy{unit_suffix}"

is_datetime = isinstance(time_arr[0], (dt.datetime, np.datetime64))
x_axis_type = "datetime" if is_datetime else "linear"

t_start, t_end, dw_val, initial_window_end = get_time_bounds(time_arr)

sources = {}
color_mappers = {}

for key in CHANNEL_KEYS:
    spec = specs_dict[key]
    sources[key] = ColumnDataSource(
        data=dict(
            image=[spec],
            x=[t_start],
            y=[energy_arr[0]],
            dw=[dw_val],
            dh=[energy_arr[-1] - energy_arr[0]],
        )
    )
    color_mappers[key] = LinearColorMapper(
        palette="Plasma256",
        low=float(np.nanpercentile(spec, 5)),
        high=float(np.nanpercentile(spec, 99)),
    )

# --- 3. Build Synchronized Plots ---
shared_detail_x_range = Range1d(start=t_start, end=initial_window_end)
shared_detail_y_range = Range1d(start=energy_arr[0], end=energy_arr[-1])

shared_overview_x_range = Range1d(start=t_start, end=t_end)
shared_overview_y_range = Range1d(start=energy_arr[0], end=energy_arr[-1])

detail_plots = []
overview_plots = []

time_hover_fmt = (
    ("Time", "$x{%F %H:%M:%S.%3N}") if is_datetime else ("Time", "$x{0.0000} s")
)
energy_hover_fmt = (f"Energy{unit_suffix}", "$y{0.00}")

for i, key in enumerate(CHANNEL_KEYS):
    is_bottom_row = i >= 2
    is_left_col = i % 2 == 0

    # A. Detail Plot
    p_det = figure(
        title=f"Detail — Channel {key}",
        frame_width=520,
        frame_height=300,
        x_axis_type=x_axis_type,
        x_range=shared_detail_x_range,
        y_range=shared_detail_y_range,
        x_axis_label="Time" if is_bottom_row else None,
        y_axis_label=detail_y_label if is_left_col else None,
        tools="pan,box_zoom,reset,save",
    )
    p_det.xaxis.visible = is_bottom_row
    p_det.yaxis.visible = is_left_col

    p_det.image(
        image="image",
        x="x",
        y="y",
        dw="dw",
        dh="dh",
        source=sources[key],
        color_mapper=color_mappers[key],
    )

    hover = HoverTool(
        tooltips=[
            ("Channel", str(key)),
            time_hover_fmt,
            energy_hover_fmt,
            ("Counts", "@image{0}"),
        ],
        formatters={"$x": "datetime"} if is_datetime else {},
        mode="mouse",
    )
    p_det.add_tools(hover)

    w_span = Span(
        dimension="width", line_dash="dashed", line_width=1, line_color="white"
    )
    h_span = Span(
        dimension="height", line_dash="dashed", line_width=1, line_color="white"
    )
    p_det.add_tools(CrosshairTool(overlay=[w_span, h_span]))

    color_bar = ColorBar(color_mapper=color_mappers[key], label_standoff=8, width=10)
    p_det.add_layout(color_bar, "right")
    detail_plots.append(p_det)

    # B. Overview Plot
    p_ov = figure(
        title=f"Overview — Channel {key}",
        frame_width=555,
        frame_height=85,
        x_axis_type=x_axis_type,
        x_range=shared_overview_x_range,
        y_range=shared_overview_y_range,
        x_axis_label="Full Timeline (drag any box to scrub)" if is_bottom_row else None,
        y_axis_label=overview_y_label if is_left_col else None,
        tools="",
        toolbar_location=None,
    )
    p_ov.xaxis.visible = is_bottom_row
    p_ov.yaxis.visible = is_left_col
    p_ov.yaxis.ticker.desired_num_ticks = 3

    p_ov.image(
        image="image",
        x="x",
        y="y",
        dw="dw",
        dh="dh",
        source=sources[key],
        color_mapper=color_mappers[key],
    )

    range_tool = RangeTool(x_range=shared_detail_x_range)
    range_tool.overlay.fill_color = "white"
    range_tool.overlay.fill_alpha = 0.25
    range_tool.overlay.line_color = "yellow"
    p_ov.add_tools(range_tool)

    overview_plots.append(p_ov)

# --- 4. Controls, Progress Bar & Callbacks ---
file_select = Select(
    title="Select Level 2 ASDF File:",
    value=initial_file,
    options=available_files,
    width=450,
)

xscale_input = TextInput(
    title="X Scale (Time Bin):",
    value=str(DEFAULT_XSCALE),
    width=140,
)

yscale_input = TextInput(
    title="Y Scale (Energy Bin):",
    value=str(DEFAULT_YSCALE),
    width=140,
)

apply_button = Button(
    label="Apply Scales",
    button_type="primary",
    width=120,
    align="end",
)

loading_bar = Div(text="", width=900, visible=False)


def render_progress_html(percent, status_text):
    return f"""
    <div style="margin: 6px 0; font-family: sans-serif; font-size: 13px; color: #333;">
        <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
            <span><strong>{status_text}</strong></span>
            <span>{percent}%</span>
        </div>
        <div style="width: 100%; height: 12px; background-color: #e9ecef; border-radius: 6px; overflow: hidden; box-shadow: inset 0 1px 2px rgba(0,0,0,0.1);">
            <div style="
                width: {percent}%;
                height: 100%;
                background: linear-gradient(90deg, #2b7bba, #4da3ff);
                transition: width 0.25s ease;
            "></div>
        </div>
    </div>
    """


def set_controls_disabled(disabled):
    file_select.disabled = disabled
    xscale_input.disabled = disabled
    yscale_input.disabled = disabled
    apply_button.disabled = disabled


def parse_positive_int(text_val, default_val):
    try:
        return max(1, int(str(text_val).strip()))
    except ValueError:
        return default_val


def start_reload(reset_zoom=True):
    """Step 1: Show the progress bar immediately and yield to the browser."""
    if apply_button.disabled:
        return

    filepath = file_select.value
    is_new_file = RAW_CACHE["filepath"] != filepath
    msg = (
        f"Loading sparse Level2 data from {os.path.basename(filepath)}..."
        if is_new_file
        else "Rebinning cached QuadSpectrogram..."
    )

    set_controls_disabled(True)
    loading_bar.text = render_progress_html(20 if is_new_file else 45, msg)
    loading_bar.visible = True

    curdoc().add_next_tick_callback(lambda: step_load_file(filepath, reset_zoom))


def step_load_file(filepath, reset_zoom):
    """Step 2: Instantiate Level2 (if new file), then advance progress bar before rebinning."""
    try:
        load_level2_to_memory(filepath)
        loading_bar.text = render_progress_html(
            65, "Rebinning 4 sparse detector channels..."
        )
        curdoc().add_next_tick_callback(
            lambda: step_bin_and_render(filepath, reset_zoom)
        )
    except Exception as e:
        loading_bar.text = f"<div style='color: #b00020; font-weight: bold;'>Error loading file: {e}</div>"
        set_controls_disabled(False)


def step_bin_and_render(filepath, reset_zoom):
    """Step 3: Rebin via Level2.rebin(), convert to dense arrays, and update plots."""
    try:
        xs = parse_positive_int(xscale_input.value, DEFAULT_XSCALE)
        ys = parse_positive_int(yscale_input.value, DEFAULT_YSCALE)
        xscale_input.value = str(xs)
        yscale_input.value = str(ys)

        new_specs, new_time, new_energy, new_unit = bin_cached_spectrograms(
            filepath, xscale=xs, yscale=ys
        )
        new_start, new_end, new_dw, new_zoom_end = get_time_bounds(new_time)

        new_unit_suffix = f" ({new_unit})" if new_unit else ""
        for idx, key in enumerate(CHANNEL_KEYS):
            spec = new_specs[key]
            color_mappers[key].low = float(np.nanpercentile(spec, 5))
            color_mappers[key].high = float(np.nanpercentile(spec, 99))

            sources[key].data = dict(
                image=[spec],
                x=[new_start],
                y=[new_energy[0]],
                dw=[new_dw],
                dh=[new_energy[-1] - new_energy[0]],
            )

            if idx % 2 == 0:
                detail_plots[idx].yaxis.axis_label = f"Energy{new_unit_suffix}"
                overview_plots[idx].yaxis.axis_label = f"Energy{new_unit_suffix}"

        shared_overview_x_range.start = new_start
        shared_overview_x_range.end = new_end
        shared_overview_y_range.start = new_energy[0]
        shared_overview_y_range.end = new_energy[-1]

        shared_detail_y_range.start = new_energy[0]
        shared_detail_y_range.end = new_energy[-1]

        if reset_zoom:
            shared_detail_x_range.start = new_start
            shared_detail_x_range.end = new_zoom_end
    finally:
        loading_bar.visible = False
        set_controls_disabled(False)


def on_file_change(attr, old, new):
    start_reload(reset_zoom=True)


def on_scale_change(attr, old, new):
    start_reload(reset_zoom=False)


def on_apply_click():
    start_reload(reset_zoom=False)


file_select.on_change("value", on_file_change)
xscale_input.on_change("value", on_scale_change)
yscale_input.on_change("value", on_scale_change)
apply_button.on_click(on_apply_click)

controls_row = row(file_select, xscale_input, yscale_input, apply_button)

# --- 5. Layout ---
overview_grid = gridplot(
    [
        [overview_plots[0], overview_plots[1]],
        [overview_plots[2], overview_plots[3]],
    ],
    toolbar_location=None,
)

detail_grid = gridplot(
    [
        [detail_plots[0], detail_plots[1]],
        [detail_plots[2], detail_plots[3]],
    ],
    merge_tools=True,
)

layout = column(controls_row, loading_bar, overview_grid, detail_grid)
curdoc().add_root(layout)
curdoc().title = "4-Channel Level 2 ASDF Spectrogram Inspector"
