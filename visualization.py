"""Visualization helpers for Streamlit and downloadable images."""

from __future__ import annotations

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from kinematics import KinematicsResult, LinkageConfig


def mechanism_figure(
    config: LinkageConfig,
    result: KinematicsResult,
    index: int,
    cylinder_axis_deg: float,
) -> go.Figure:
    om = np.array(config.motor_origin, dtype=float)
    ob = np.array(config.output_origin, dtype=float)
    index = int(np.clip(index, 0, len(result.theta_deg) - 1))
    a = result.motor_a[index]
    b = result.joint_b[index]
    e = np.array([np.cos(np.radians(cylinder_axis_deg)), np.sin(np.radians(cylinder_axis_deg))])

    points = np.vstack([om, a, b, ob])
    mins = np.nanmin(np.vstack([points, result.joint_b]), axis=0) - 20
    maxs = np.nanmax(np.vstack([points, result.joint_b]), axis=0) + 20
    center = (mins + maxs) / 2.0
    span = max(float(maxs[0] - mins[0]), float(maxs[1] - mins[1]), 1.0)
    x_range = [center[0] - span / 2, center[0] + span / 2]
    y_range = [center[1] - span / 2, center[1] + span / 2]

    axis_start = b - e * 35
    axis_end = b + e * 70

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=result.joint_b[:, 0], y=result.joint_b[:, 1], mode="lines", name="B 이동경로"))
    fig.add_trace(go.Scatter(x=[om[0], a[0]], y=[om[1], a[1]], mode="lines+markers", name="모터 링크"))
    fig.add_trace(go.Scatter(x=[a[0], b[0]], y=[a[1], b[1]], mode="lines+markers", name="커플러 링크"))
    fig.add_trace(go.Scatter(x=[ob[0], b[0]], y=[ob[1], b[1]], mode="lines+markers", name="출력 링크"))
    fig.add_trace(
        go.Scatter(
            x=[axis_start[0], axis_end[0]],
            y=[axis_start[1], axis_end[1]],
            mode="lines",
            line={"dash": "dash"},
            name="마스터 실린더 축",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[om[0], ob[0]],
            y=[om[1], ob[1]],
            mode="markers+text",
            text=["Om", "Ob"],
            textposition="top center",
            name="회전축",
        )
    )
    fig.update_layout(
        height=540,
        margin={"l": 10, "r": 10, "t": 35, "b": 10},
        title=f"모터각 {result.theta_deg[index]:.2f} deg",
        xaxis_title="x (mm)",
        yaxis_title="y (mm)",
        legend_orientation="h",
    )
    fig.update_xaxes(range=x_range, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=y_range)
    return fig


def performance_figure(frame, x_col: str, y_col: str, title: str, y_title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frame[x_col], y=frame[y_col], mode="lines", name=y_title))
    fig.update_layout(
        height=360,
        title=title,
        xaxis_title=x_col,
        yaxis_title=y_title,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
    )
    return fig


def matplotlib_png(frame, x_col: str, y_col: str, title: str, y_label: str) -> bytes:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(frame[x_col], frame[y_col], linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    buffer.seek(0)
    return buffer.getvalue()
