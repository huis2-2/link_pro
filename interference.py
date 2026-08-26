"""Conservative 2D interference checks for linkage centre lines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from kinematics import KinematicsResult, LinkageConfig


@dataclass(frozen=True)
class InterferenceConfig:
    link_width_mm: float
    min_clearance_mm: float


@dataclass
class InterferenceResult:
    dataframe: pd.DataFrame
    summary: dict[str, object]
    messages: list[str]


def _point_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1.0e-12:
        return float(np.linalg.norm(point - a))
    t = float(np.clip(np.dot(point - a, ab) / denom, 0.0, 1.0))
    closest = a + t * ab
    return float(np.linalg.norm(point - closest))


def _segments_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    distances = [
        _point_segment_distance(a0, b0, b1),
        _point_segment_distance(a1, b0, b1),
        _point_segment_distance(b0, a0, a1),
        _point_segment_distance(b1, a0, a1),
    ]
    return min(distances)


def analyze_interference(
    config: LinkageConfig, kin: KinematicsResult, interference: InterferenceConfig
) -> InterferenceResult:
    om = np.array(config.motor_origin, dtype=float)
    ob = np.array(config.output_origin, dtype=float)
    link_pair_limit = interference.link_width_mm + interference.min_clearance_mm
    axis_limit = interference.link_width_mm / 2.0 + interference.min_clearance_mm

    rows: list[dict[str, object]] = []
    messages: list[str] = []
    for i, valid in enumerate(kin.valid):
        if not valid:
            rows.append(
                {
                    "motor_angle_deg": kin.theta_deg[i],
                    "motor_output_centerline_clearance_mm": np.nan,
                    "motor_to_output_axis_clearance_mm": np.nan,
                    "coupler_to_motor_axis_clearance_mm": np.nan,
                    "coupler_to_output_axis_clearance_mm": np.nan,
                    "interference": False,
                }
            )
            continue

        a = kin.motor_a[i]
        b = kin.joint_b[i]
        motor_output = _segments_distance(om, a, ob, b)
        motor_to_ob = _point_segment_distance(ob, om, a)
        coupler_to_om = _point_segment_distance(om, a, b)
        coupler_to_ob = _point_segment_distance(ob, a, b)

        fail = (
            motor_output < link_pair_limit
            or motor_to_ob < axis_limit
            or coupler_to_om < axis_limit
            or coupler_to_ob < axis_limit
        )
        if fail and len(messages) < 10:
            messages.append(f"{kin.theta_deg[i]:.3f} deg: 2D 중심선 기준 최소 여유간격 미만입니다.")

        rows.append(
            {
                "motor_angle_deg": kin.theta_deg[i],
                "motor_output_centerline_clearance_mm": motor_output,
                "motor_to_output_axis_clearance_mm": motor_to_ob,
                "coupler_to_motor_axis_clearance_mm": coupler_to_om,
                "coupler_to_output_axis_clearance_mm": coupler_to_ob,
                "interference": fail,
            }
        )

    frame = pd.DataFrame(rows)
    clearance_cols = [
        "motor_output_centerline_clearance_mm",
        "motor_to_output_axis_clearance_mm",
        "coupler_to_motor_axis_clearance_mm",
        "coupler_to_output_axis_clearance_mm",
    ]
    clearance_values = frame[clearance_cols].to_numpy() if len(frame) else np.array([])
    finite_clearance = clearance_values[np.isfinite(clearance_values)]
    min_clearance = float(np.min(finite_clearance)) if len(finite_clearance) else np.nan
    summary = {
        "간섭 없음": not bool(frame["interference"].any()) if len(frame) else False,
        "최소 계산 여유 mm": min_clearance,
        "링크 중심선 허용거리 mm": link_pair_limit,
        "축-링크 허용거리 mm": axis_limit,
    }
    if messages:
        messages.append("3D 부품 형상은 입력되지 않았으므로 실제 물리 간섭 판정은 별도 CAD 검토가 필요합니다.")
    return InterferenceResult(frame, summary, messages)
