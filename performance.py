"""Performance calculations for the brake actuator four-bar linkage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from kinematics import KinematicsResult


@dataclass(frozen=True)
class PerformanceConfig:
    cylinder_axis_deg: float
    motor_speed_deg_s: float
    motor_torque_nm: float
    efficiency: float
    actuation_stroke_mm: float | None = None
    required_total_stroke_mm: float | None = None
    measured_total_stroke_mm: float | None = None
    target_response_time_s: float | None = None
    target_initial_speed_mm_s: float | None = None
    target_output_force_n: float | None = None
    initial_region_ratio: float = 0.60
    final_region_ratio: float = 0.20
    singular_derivative_eps: float = 1.0e-4
    positive_displacement_mode: str = "axis"
    positive_reference_point: tuple[float, float] | None = None


@dataclass
class PerformanceResult:
    dataframe: pd.DataFrame
    summary: dict[str, object]
    messages: list[str]


def _first_crossing_time(x: np.ndarray, t: np.ndarray, target: float) -> float | None:
    valid = np.isfinite(x) & np.isfinite(t)
    x = x[valid]
    t = t[valid]
    if len(x) == 0:
        return None
    if x[0] >= target:
        return float(t[0])
    hits = np.where(x >= target)[0]
    if len(hits) == 0:
        return None
    i = int(hits[0])
    if i == 0:
        return float(t[i])
    x0, x1 = x[i - 1], x[i]
    t0, t1 = t[i - 1], t[i]
    if abs(x1 - x0) < 1.0e-12:
        return float(t1)
    return float(t0 + (target - x0) * (t1 - t0) / (x1 - x0))


def analyze_performance(kin: KinematicsResult, config: PerformanceConfig) -> PerformanceResult:
    messages: list[str] = []
    e = np.array(
        [
            np.cos(np.radians(config.cylinder_axis_deg)),
            np.sin(np.radians(config.cylinder_axis_deg)),
        ]
    )

    b = kin.joint_b
    if not np.any(kin.valid):
        frame = pd.DataFrame()
        return PerformanceResult(frame, {"구동 가능": False}, ["유효한 기구학 해가 없습니다."])

    first_valid = int(np.where(kin.valid)[0][0])
    b0 = b[first_valid].copy()
    axis_displacement = (b - b0) @ e
    if config.positive_displacement_mode == "axis":
        raw_displacement = axis_displacement
    elif config.positive_displacement_mode == "toward_reference":
        if config.positive_reference_point is None:
            messages.append("양의 변위 기준점이 없어 입력한 실린더 축 방향을 그대로 사용합니다.")
            raw_displacement = axis_displacement
        else:
            reference = np.array(config.positive_reference_point, dtype=float)
            reference_projection = float((reference - b0) @ e)
            if abs(reference_projection) < 1.0e-9:
                messages.append("양의 변위 기준점이 실린더 축과 거의 수직이라 입력한 축 방향을 그대로 사용합니다.")
                direction_sign = 1.0
            else:
                direction_sign = 1.0 if reference_projection > 0.0 else -1.0
            raw_displacement = axis_displacement * direction_sign
    else:
        raise ValueError("positive_displacement_mode는 axis 또는 toward_reference여야 합니다.")
    raw_displacement[~kin.valid] = np.nan

    raw_total_stroke = float(max(0.0, np.nanmax(raw_displacement)))
    stroke_scale = 1.0
    if config.measured_total_stroke_mm is not None:
        if raw_total_stroke > 1.0e-12 and np.isfinite(raw_total_stroke):
            stroke_scale = float(config.measured_total_stroke_mm) / raw_total_stroke
            if stroke_scale < 0.5 or stroke_scale > 2.0:
                messages.append(
                    "실험 총스트로크 보정계수가 큽니다. 보정된 변위비로 이론 힘을 계산하므로 "
                    "기구 형상 입력이 실제와 다르면 출력힘도 크게 달라질 수 있습니다."
                )
        else:
            messages.append("기구 변위가 0이라 실험 총스트로크 보정을 적용할 수 없습니다.")

    displacement = raw_displacement * stroke_scale

    dx_dtheta = np.full_like(displacement, np.nan, dtype=float)
    valid_indices = np.where(kin.valid & np.isfinite(displacement))[0]
    if len(valid_indices) >= 2:
        dx_dtheta[valid_indices] = np.gradient(
            displacement[valid_indices], kin.theta_rad[valid_indices]
        )
    else:
        messages.append("유효한 계산점이 2개 미만이라 변위비를 계산할 수 없습니다.")

    omega = np.radians(config.motor_speed_deg_s)
    elapsed_s = np.full_like(displacement, np.nan, dtype=float)
    if omega > 0:
        elapsed_s = np.abs(kin.theta_rad - kin.theta_rad[0]) / omega
    else:
        messages.append("모터 각속도가 0보다 커야 시간/속도 계산이 가능합니다.")

    velocity = dx_dtheta * omega
    near_singular = np.abs(dx_dtheta) < config.singular_derivative_eps
    force = np.full_like(dx_dtheta, np.nan, dtype=float)
    force[~near_singular] = config.efficiency * config.motor_torque_nm * 1000.0 / dx_dtheta[
        ~near_singular
    ]
    abs_force = np.abs(force)

    if np.any(near_singular & kin.valid):
        messages.append("dx/dtheta가 0에 가까운 특이점 접근 구간이 있습니다. 해당 힘 값은 표시하지 않습니다.")

    displacement_range = float(np.nanmax(displacement) - np.nanmin(displacement))
    total_stroke = float(max(0.0, np.nanmax(displacement)))
    final_disp = float(displacement[valid_indices[-1]]) if len(valid_indices) else float("nan")
    stroke_for_regions = config.required_total_stroke_mm or max(abs(final_disp), total_stroke, displacement_range)
    if stroke_for_regions <= 0 or not np.isfinite(stroke_for_regions):
        stroke_for_regions = max(total_stroke, 1.0)

    positive_progress = displacement
    initial_mask = kin.valid & (positive_progress >= 0) & (
        positive_progress <= config.initial_region_ratio * stroke_for_regions
    )
    final_mask = kin.valid & (
        positive_progress >= (1.0 - config.final_region_ratio) * stroke_for_regions
    )

    response_time = None
    if config.actuation_stroke_mm is not None:
        response_time = _first_crossing_time(displacement, elapsed_s, config.actuation_stroke_mm)
        if response_time is None:
            messages.append("유압 작동 개시 스트로크에 도달하지 못했습니다.")

    initial_mean_speed = float(np.nanmean(np.abs(velocity[initial_mask]))) if np.any(initial_mask) else np.nan
    initial_max_speed = float(np.nanmax(np.abs(velocity[initial_mask]))) if np.any(initial_mask) else np.nan
    final_min_speed = float(np.nanmin(np.abs(velocity[final_mask]))) if np.any(final_mask) else np.nan
    final_force_values = abs_force[final_mask]
    final_force_values = final_force_values[np.isfinite(final_force_values)]
    final_min_force = float(np.nanmin(final_force_values)) if len(final_force_values) else np.nan
    final_median_force = float(np.nanmedian(final_force_values)) if len(final_force_values) else np.nan
    final_max_force = float(np.nanmax(final_force_values)) if len(final_force_values) else np.nan
    final_last_force = float(abs_force[valid_indices[-1]]) if len(valid_indices) else np.nan

    finite_force_mask = kin.valid & np.isfinite(abs_force) & np.isfinite(dx_dtheta)
    if np.count_nonzero(finite_force_mask) >= 3:
        finite_force = abs_force[finite_force_mask]
        typical_force = float(np.nanpercentile(finite_force, 25))
        peak_index = int(np.where(finite_force_mask)[0][np.nanargmax(finite_force)])
        peak_force = float(abs_force[peak_index])
        small_derivative_limit = max(config.singular_derivative_eps * 10.0, 1.0)
        if (
            np.isfinite(typical_force)
            and typical_force > 0.0
            and peak_force >= typical_force * 5.0
            and abs(float(dx_dtheta[peak_index])) <= small_derivative_limit
        ):
            messages.append(
                f"{kin.theta_deg[peak_index]:.3f} deg 부근 출력힘 피크는 dx/dtheta가 작아 생긴 "
                "이론 기구비 스파이크일 수 있습니다. 실측 힘과 비교할 때는 최종 출력힘 또는 "
                "후반 최소/중앙 출력힘을 함께 확인하세요."
            )

    pass_items: dict[str, bool | None] = {}
    if config.target_response_time_s is not None:
        pass_items["초기 응답시간"] = response_time is not None and response_time <= config.target_response_time_s
    if config.target_initial_speed_mm_s is not None:
        pass_items["초기 평균속도"] = (
            np.isfinite(initial_mean_speed) and initial_mean_speed >= config.target_initial_speed_mm_s
        )
    if config.target_output_force_n is not None:
        pass_items["후반 출력힘"] = (
            np.isfinite(final_min_force) and final_min_force >= config.target_output_force_n
        )
    if config.required_total_stroke_mm is not None:
        pass_items["총 스트로크"] = total_stroke >= config.required_total_stroke_mm

    summary: dict[str, object] = {
        "구동 가능": bool(np.all(kin.valid) and not np.any(kin.branch_jump)),
        "총 스트로크 mm": total_stroke,
        "보정 전 총 스트로크 mm": raw_total_stroke,
        "스트로크 보정계수": stroke_scale,
        "전체 변위 범위 mm": displacement_range,
        "최종 변위 mm": final_disp,
        "유압 작동 개시 도달시간 s": response_time,
        "초기 평균속도 mm/s": initial_mean_speed,
        "초기 최대속도 mm/s": initial_max_speed,
        "후반 최소속도 mm/s": final_min_speed,
        "후반 최소 출력힘 N": final_min_force,
        "후반 중앙 출력힘 N": final_median_force,
        "후반 최대 출력힘 N": final_max_force,
        "최종 출력힘 N": final_last_force,
        "dx/dtheta 최소 mm/rad": float(np.nanmin(dx_dtheta)),
        "dx/dtheta 최대 mm/rad": float(np.nanmax(dx_dtheta)),
        "특이점 접근": bool(np.any(near_singular & kin.valid)),
        "목표 판정": pass_items,
        "전체 PASS": bool(pass_items) and all(v is True for v in pass_items.values()),
    }

    frame = pd.DataFrame(
        {
            "motor_angle_deg": kin.theta_deg,
            "output_angle_deg": kin.output_angle_deg,
            "coupler_angle_deg": kin.coupler_angle_deg,
            "cylinder_displacement_mm": displacement,
            "raw_cylinder_displacement_mm": raw_displacement,
            "dx_dtheta_mm_per_rad": dx_dtheta,
            "velocity_mm_s": velocity,
            "force_n": force,
            "abs_force_n": abs_force,
            "elapsed_s": elapsed_s,
            "near_singular": near_singular,
            "valid": kin.valid,
            "branch_jump": kin.branch_jump,
        }
    )
    return PerformanceResult(frame, summary, messages)
