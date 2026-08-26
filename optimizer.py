"""Grid comparison tools for linkage design candidates."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from kinematics import LinkageConfig, angle_grid, solve_positions
from interference import InterferenceConfig, analyze_interference
from performance import PerformanceConfig, analyze_performance


@dataclass(frozen=True)
class RangeSpec:
    minimum: float
    maximum: float
    step: float

    def values(self) -> list[float]:
        if self.step <= 0:
            raise ValueError("범위 간격은 0보다 커야 합니다.")
        if self.maximum < self.minimum:
            raise ValueError("최대값은 최소값보다 커야 합니다.")
        n = int(np.floor((self.maximum - self.minimum) / self.step))
        values = [self.minimum + i * self.step for i in range(n + 1)]
        if not np.isclose(values[-1], self.maximum):
            values.append(self.maximum)
        return [float(v) for v in values]


@dataclass(frozen=True)
class SearchConfig:
    lm: RangeSpec
    lc: RangeSpec
    lb: RangeSpec
    output_y: RangeSpec
    output_x: float
    assembly_mode: str
    theta_start_deg: float
    theta_end_deg: float
    theta_step_deg: float
    direction: str
    max_combinations: int = 5000


def estimate_combinations(config: SearchConfig) -> int:
    return (
        len(config.lm.values())
        * len(config.lc.values())
        * len(config.lb.values())
        * len(config.output_y.values())
    )


def run_search(
    search: SearchConfig,
    perf_config: PerformanceConfig,
    interference_config: InterferenceConfig | None = None,
) -> pd.DataFrame:
    theta = angle_grid(
        search.theta_start_deg,
        search.theta_end_deg,
        search.theta_step_deg,
        search.direction,
    )
    rows: list[dict[str, object]] = []
    total = estimate_combinations(search)
    if total > search.max_combinations:
        raise ValueError(f"예상 조합 수 {total}개가 제한 {search.max_combinations}개를 초과합니다.")

    for lm, lc, lb, output_y in product(
        search.lm.values(), search.lc.values(), search.lb.values(), search.output_y.values()
    ):
        kin_config = LinkageConfig(
            lm=lm,
            lc=lc,
            lb=lb,
            motor_origin=(0.0, 0.0),
            output_origin=(search.output_x, output_y),
            assembly_mode=search.assembly_mode,
            closure_mode="virtual_closure",
        )
        kin = solve_positions(kin_config, theta)
        perf = analyze_performance(kin, perf_config)
        interference_summary = {"간섭 없음": None, "최소 계산 여유 mm": np.nan}
        interference_messages: list[str] = []
        if interference_config is not None:
            interference = analyze_interference(kin_config, kin, interference_config)
            interference_summary = interference.summary
            interference_messages = interference.messages
        reasons = list(kin.messages) + list(perf.messages) + interference_messages
        summary = perf.summary
        pass_items = summary.get("목표 판정", {})
        rows.append(
            {
                "lm_mm": lm,
                "lc_mm": lc,
                "lb_mm": lb,
                "output_x_mm": search.output_x,
                "output_y_mm": output_y,
                "assembly_possible": bool(np.any(kin.valid)),
                "full_range_possible": summary.get("구동 가능", False),
                "total_stroke_mm": summary.get("총 스트로크 mm", np.nan),
                "raw_total_stroke_mm": summary.get("보정 전 총 스트로크 mm", np.nan),
                "stroke_scale": summary.get("스트로크 보정계수", np.nan),
                "response_time_s": summary.get("유압 작동 개시 도달시간 s", None),
                "initial_mean_speed_mm_s": summary.get("초기 평균속도 mm/s", np.nan),
                "initial_max_speed_mm_s": summary.get("초기 최대속도 mm/s", np.nan),
                "final_min_speed_mm_s": summary.get("후반 최소속도 mm/s", np.nan),
                "final_min_force_n": summary.get("후반 최소 출력힘 N", np.nan),
                "final_median_force_n": summary.get("후반 중앙 출력힘 N", np.nan),
                "final_max_force_n": summary.get("후반 최대 출력힘 N", np.nan),
                "final_force_n": summary.get("최종 출력힘 N", np.nan),
                "dx_dtheta_min": summary.get("dx/dtheta 최소 mm/rad", np.nan),
                "dx_dtheta_max": summary.get("dx/dtheta 최대 mm/rad", np.nan),
                "near_singular": summary.get("특이점 접근", False),
                "clearance_ok": interference_summary.get("간섭 없음"),
                "min_clearance_mm": interference_summary.get("최소 계산 여유 mm", np.nan),
                "targets_pass": summary.get("전체 PASS", False),
                "pass_detail": "; ".join(f"{k}:{'PASS' if v else 'FAIL'}" for k, v in pass_items.items()),
                "exclude_reason": " / ".join(reasons[:5]),
            }
        )
    return pd.DataFrame(rows)
