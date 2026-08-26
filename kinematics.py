"""Planar four-bar linkage position analysis."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, sin, sqrt

import numpy as np


EPS = 1.0e-9
ASSEMBLY_MARGIN_MM = 0.1


@dataclass(frozen=True)
class LinkageConfig:
    """Geometric definition of the linkage in millimetres and degrees."""

    lm: float
    lc: float
    lb: float
    motor_origin: tuple[float, float]
    output_origin: tuple[float, float]
    assembly_mode: str = "open"
    closure_mode: str = "strict"
    closure_tolerance: float = 1.0e-5
    branch_jump_limit_deg: float = 120.0


@dataclass
class KinematicsResult:
    theta_deg: np.ndarray
    theta_rad: np.ndarray
    motor_a: np.ndarray
    joint_b: np.ndarray
    coupler_angle_deg: np.ndarray
    output_angle_deg: np.ndarray
    residual_mm: np.ndarray
    valid: np.ndarray
    singular: np.ndarray
    branch_jump: np.ndarray
    messages: list[str]

    @property
    def all_valid(self) -> bool:
        return bool(np.all(self.valid) and not np.any(self.branch_jump))


@dataclass(frozen=True)
class LinkLengthAdjustment:
    lc: float
    lb: float
    min_distance_mm: float
    max_distance_mm: float
    adjusted: bool
    message: str | None = None


def angle_grid(start_deg: float, end_deg: float, step_deg: float, direction: str) -> np.ndarray:
    """Create a monotonic angle grid following the requested rotation direction."""

    if step_deg <= 0:
        raise ValueError("계산 간격은 0보다 커야 합니다.")
    sign = 1.0 if direction == "ccw" else -1.0
    span = end_deg - start_deg
    if direction == "ccw" and span < 0:
        span += 360.0
    if direction == "cw" and span > 0:
        span -= 360.0

    n_steps = max(1, int(abs(span) / step_deg))
    values = start_deg + sign * np.arange(n_steps + 1) * step_deg
    target = start_deg + span
    if (direction == "ccw" and values[-1] < target) or (direction == "cw" and values[-1] > target):
        values = np.append(values, target)
    else:
        values[-1] = target
    return values.astype(float)


def wrap_angle_diff_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _circle_intersections(
    p0: np.ndarray, r0: float, p1: np.ndarray, r1: float
) -> tuple[np.ndarray, np.ndarray] | None:
    d = float(np.linalg.norm(p1 - p0))
    if d < EPS:
        if abs(r0 - r1) <= EPS:
            return p0 + np.array([r0, 0.0]), p0 - np.array([r0, 0.0])
        return None
    if d > r0 + r1 + EPS:
        return None
    if d < abs(r0 - r1) - EPS:
        return None

    a = (r0**2 - r1**2 + d**2) / (2.0 * d)
    h2 = r0**2 - a**2
    if h2 < -EPS:
        return None
    h = sqrt(max(0.0, h2))
    ex = (p1 - p0) / d
    base = p0 + a * ex
    normal = np.array([-ex[1], ex[0]])
    return base + h * normal, base - h * normal


def _virtual_closure_point(
    p0: np.ndarray,
    r0: float,
    p1: np.ndarray,
    r1: float,
    previous: np.ndarray | None,
) -> np.ndarray:
    """Return the least-error collinear joint point when rigid circles do not meet."""

    delta = p1 - p0
    d = float(np.linalg.norm(delta))
    if d < EPS:
        direction = np.array([1.0, 0.0])
        if previous is not None and np.all(np.isfinite(previous)):
            prev_delta = previous - p0
            if np.linalg.norm(prev_delta) > EPS:
                direction = prev_delta / np.linalg.norm(prev_delta)
        return p0 + direction * ((r0 + r1) / 2.0)

    direction = delta / d
    if d > r0 + r1:
        distance_from_p0 = (r0 + d - r1) / 2.0
    elif r0 > r1:
        distance_from_p0 = (r0 + d + r1) / 2.0
    else:
        distance_from_p0 = (r0 + d - r1) / 2.0

    return p0 + direction * distance_from_p0


def motor_output_distances(
    lm: float,
    motor_origin: tuple[float, float],
    output_origin: tuple[float, float],
    theta_deg: np.ndarray,
) -> np.ndarray:
    om = np.array(motor_origin, dtype=float)
    ob = np.array(output_origin, dtype=float)
    theta_rad = np.radians(theta_deg)
    motor_a = om + float(lm) * np.column_stack((np.cos(theta_rad), np.sin(theta_rad)))
    return np.linalg.norm(ob - motor_a, axis=1)


def adjust_lengths_for_assembly(
    lm: float,
    lc: float,
    lb: float,
    motor_origin: tuple[float, float],
    output_origin: tuple[float, float],
    theta_deg: np.ndarray,
    margin_mm: float = ASSEMBLY_MARGIN_MM,
) -> LinkLengthAdjustment:
    distances = motor_output_distances(lm, motor_origin, output_origin, theta_deg)
    min_distance = float(np.nanmin(distances))
    max_distance = float(np.nanmax(distances))
    max_difference = max(0.0, min_distance - margin_mm)
    required_sum = max_distance + margin_mm

    adjusted_lc = float(lc)
    adjusted_lb = float(lb)

    if abs(adjusted_lc - adjusted_lb) > max_difference:
        if adjusted_lc < adjusted_lb:
            adjusted_lc = adjusted_lb - max_difference
        else:
            adjusted_lb = adjusted_lc - max_difference

    deficit = required_sum - (adjusted_lc + adjusted_lb)
    if deficit > 0.0:
        if adjusted_lc < adjusted_lb:
            add_to_lc = min(deficit, adjusted_lb - adjusted_lc)
            adjusted_lc += add_to_lc
            deficit -= add_to_lc
        elif adjusted_lb < adjusted_lc:
            add_to_lb = min(deficit, adjusted_lc - adjusted_lb)
            adjusted_lb += add_to_lb
            deficit -= add_to_lb
        if deficit > 0.0:
            adjusted_lc += deficit / 2.0
            adjusted_lb += deficit / 2.0

    adjusted = not (np.isclose(adjusted_lc, lc) and np.isclose(adjusted_lb, lb))
    message = None
    if adjusted:
        message = (
            "조립 가능 조건에 맞추기 위해 링크 길이를 자동 보정했습니다: "
            f"lc {lc:.3f} -> {adjusted_lc:.3f} mm, "
            f"lb {lb:.3f} -> {adjusted_lb:.3f} mm. "
            f"필요 A-출력축 거리 범위는 {min_distance:.3f}~{max_distance:.3f} mm입니다."
        )

    return LinkLengthAdjustment(
        lc=adjusted_lc,
        lb=adjusted_lb,
        min_distance_mm=min_distance,
        max_distance_mm=max_distance,
        adjusted=adjusted,
        message=message,
    )


def _mode_pick(candidates: tuple[np.ndarray, np.ndarray], a: np.ndarray, ob: np.ndarray, mode: str) -> np.ndarray:
    signs = []
    reference = ob - a
    for point in candidates:
        vec = point - a
        signs.append(reference[0] * vec[1] - reference[1] * vec[0])
    if mode == "open":
        return candidates[int(np.argmax(signs))]
    if mode == "crossed":
        return candidates[int(np.argmin(signs))]
    raise ValueError("조립 모드는 open 또는 crossed 중 하나여야 합니다.")


def solve_positions(config: LinkageConfig, theta_deg: np.ndarray) -> KinematicsResult:
    """Solve the linkage for every motor angle."""

    if config.closure_mode not in {"strict", "virtual_closure"}:
        raise ValueError("closure_mode은 strict 또는 virtual_closure여야 합니다.")

    om = np.array(config.motor_origin, dtype=float)
    ob = np.array(config.output_origin, dtype=float)
    theta_rad = np.radians(theta_deg)
    n = len(theta_deg)

    motor_a = np.full((n, 2), np.nan)
    joint_b = np.full((n, 2), np.nan)
    coupler = np.full(n, np.nan)
    output = np.full(n, np.nan)
    residual = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    singular = np.zeros(n, dtype=bool)
    branch_jump = np.zeros(n, dtype=bool)
    messages: list[str] = []

    prev_b: np.ndarray | None = None
    prev_phi: float | None = None

    for i, theta in enumerate(theta_rad):
        a = om + config.lm * np.array([cos(theta), sin(theta)])
        motor_a[i] = a
        candidates = _circle_intersections(a, config.lc, ob, config.lb)
        if candidates is None:
            if config.closure_mode == "strict":
                messages.append(f"{theta_deg[i]:.3f} deg: 두 원이 만나지 않아 조립할 수 없습니다.")
                continue
            b = _virtual_closure_point(a, config.lc, ob, config.lb, prev_b)
            messages.append(
                f"{theta_deg[i]:.3f} deg: 두 원이 만나지 않아 가상 조립점으로 해석했습니다."
            )
        elif prev_b is None:
            b = _mode_pick(candidates, a, ob, config.assembly_mode)
        else:
            b = min(candidates, key=lambda p: float(np.linalg.norm(p - prev_b)))

        beta = degrees(atan2(b[1] - a[1], b[0] - a[0]))
        phi = degrees(atan2(b[1] - ob[1], b[0] - ob[0]))
        coupler_err = abs(float(np.linalg.norm(b - a)) - config.lc)
        output_err = abs(float(np.linalg.norm(b - ob)) - config.lb)
        err = max(coupler_err, output_err)

        if prev_phi is not None and wrap_angle_diff_deg(phi, prev_phi) > config.branch_jump_limit_deg:
            branch_jump[i] = True
            messages.append(f"{theta_deg[i]:.3f} deg: 출력 링크 자세가 급격히 변해 branch jumping 의심.")

        if err > config.closure_tolerance:
            messages.append(f"{theta_deg[i]:.3f} deg: 벡터 폐루프 오차 {err:.6g} mm.")

        joint_b[i] = b
        coupler[i] = beta
        output[i] = phi
        residual[i] = err
        valid[i] = err <= config.closure_tolerance or config.closure_mode == "virtual_closure"
        singular[i] = hypot(*(b - a)) < EPS
        prev_b = b
        prev_phi = phi

    if not np.any(valid):
        messages.append("전체 각도 범위에서 유효한 조립 자세를 찾지 못했습니다.")

    return KinematicsResult(
        theta_deg=theta_deg,
        theta_rad=theta_rad,
        motor_a=motor_a,
        joint_b=joint_b,
        coupler_angle_deg=coupler,
        output_angle_deg=output,
        residual_mm=residual,
        valid=valid,
        singular=singular,
        branch_jump=branch_jump,
        messages=messages,
    )


def mechanism_dataframe(result: KinematicsResult):
    import pandas as pd

    return pd.DataFrame(
        {
            "motor_angle_deg": result.theta_deg,
            "output_angle_deg": result.output_angle_deg,
            "coupler_angle_deg": result.coupler_angle_deg,
            "A_x_mm": result.motor_a[:, 0],
            "A_y_mm": result.motor_a[:, 1],
            "B_x_mm": result.joint_b[:, 0],
            "B_y_mm": result.joint_b[:, 1],
            "closure_error_mm": result.residual_mm,
            "valid": result.valid,
            "branch_jump": result.branch_jump,
        }
    )
