"""Streamlit app for brake actuator four-bar linkage analysis."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from ai_assistant import build_design_brief, generate_design_review, openai_settings
from kinematics import LinkageConfig, angle_grid, mechanism_dataframe, solve_positions
from interference import InterferenceConfig, analyze_interference
from optimizer import RangeSpec, SearchConfig, estimate_combinations, run_search
from performance import PerformanceConfig, analyze_performance
from visualization import mechanism_figure, matplotlib_png, performance_figure


MOTOR_START_DEG = 0.0
MOTOR_DIRECTION = "ccw"
LAST_CONFIG_PATH = Path(__file__).with_name(".last_linkage_input.json")


st.set_page_config(page_title="4절 링크 브레이크 액추에이터 해석", layout="wide")
st.title("4절 링크 브레이크 액추에이터 해석")


OPTIONAL_PERFORMANCE_KEYS = {
    "actuation_stroke_mm",
    "required_total_stroke_mm",
    "measured_total_stroke_mm",
    "target_response_time_s",
    "target_initial_speed_mm_s",
    "target_output_force_n",
}

DEFAULT_SESSION_VALUES = {
    "lm": 40.0,
    "lc": 90.0,
    "lb": 60.0,
    "om_x": 0.0,
    "om_y": 0.0,
    "ob_x": 80.0,
    "ob_y": 20.0,
    "motor_ccw_sweep_deg": 30.0,
    "theta_start_deg": MOTOR_START_DEG,
    "theta_end_deg": 30.0,
    "theta_step_deg": 1.0,
    "direction": MOTOR_DIRECTION,
    "assembly_mode": "open",
    "motor_torque_nm": 8.0,
    "motor_speed_deg_s": 180.0,
    "efficiency": 0.85,
    "cylinder_axis_deg": 0.0,
    "initial_region_ratio": 0.60,
    "final_region_ratio": 0.20,
    "link_width_mm": 8.0,
    "min_clearance_mm": 2.0,
}


def init_default_state() -> None:
    for key, value in DEFAULT_SESSION_VALUES.items():
        st.session_state.setdefault(key, value)


def optional_number(label: str, value: float | None, key: str, **kwargs) -> float | None:
    enabled_key = f"{key}_enabled"
    value_key = f"{key}_value"
    current = st.session_state.get(key, value)
    if enabled_key not in st.session_state:
        st.session_state[enabled_key] = current is not None
    if value_key not in st.session_state:
        st.session_state[value_key] = float(current or 0.0)

    enabled = st.checkbox(f"{label} 사용", key=enabled_key)
    if not enabled:
        st.session_state[key] = None
        return None
    st.session_state[key] = st.number_input(label, key=value_key, **kwargs)
    return st.session_state[key]


def build_perf_config() -> PerformanceConfig:
    return PerformanceConfig(
        cylinder_axis_deg=st.session_state["cylinder_axis_deg"],
        motor_speed_deg_s=st.session_state["motor_speed_deg_s"],
        motor_torque_nm=st.session_state["motor_torque_nm"],
        efficiency=st.session_state["efficiency"],
        actuation_stroke_mm=st.session_state.get("actuation_stroke_mm"),
        required_total_stroke_mm=st.session_state.get("required_total_stroke_mm"),
        measured_total_stroke_mm=st.session_state.get("measured_total_stroke_mm"),
        target_response_time_s=st.session_state.get("target_response_time_s"),
        target_initial_speed_mm_s=st.session_state.get("target_initial_speed_mm_s"),
        target_output_force_n=st.session_state.get("target_output_force_n"),
        initial_region_ratio=st.session_state["initial_region_ratio"],
        final_region_ratio=st.session_state["final_region_ratio"],
        singular_derivative_eps=st.session_state.get("singular_derivative_eps", 1.0e-4),
        positive_displacement_mode="toward_reference",
        positive_reference_point=(st.session_state["om_x"], st.session_state["om_y"]),
    )


def sync_motor_angle_state() -> None:
    sweep = float(st.session_state.get("motor_ccw_sweep_deg", 30.0))
    st.session_state["theta_start_deg"] = MOTOR_START_DEG
    st.session_state["theta_end_deg"] = sweep
    st.session_state["direction"] = MOTOR_DIRECTION


def legacy_ccw_sweep(data: dict[str, object]) -> float | None:
    if data.get("direction") != MOTOR_DIRECTION:
        return None
    start = data.get("theta_start_deg")
    end = data.get("theta_end_deg")
    if start is None or end is None:
        return None
    span = float(end) - float(start)
    if span < 0:
        span += 360.0
    return abs(span)


def set_optional_state(key: str, value: float | None) -> None:
    st.session_state[key] = value
    st.session_state[f"{key}_enabled"] = value is not None
    if value is not None:
        st.session_state[f"{key}_value"] = float(value)


def apply_loaded_config(data: dict[str, object]) -> None:
    for key in [
        "lm",
        "lc",
        "lb",
        "theta_step_deg",
        "assembly_mode",
    ]:
        if key in data:
            st.session_state[key] = data[key] if key == "assembly_mode" else float(data[key])
    if "motor_ccw_sweep_deg" in data:
        st.session_state["motor_ccw_sweep_deg"] = float(data["motor_ccw_sweep_deg"])
    else:
        sweep = legacy_ccw_sweep(data)
        if sweep is not None:
            st.session_state["motor_ccw_sweep_deg"] = sweep
    sync_motor_angle_state()
    if "motor_origin" in data:
        st.session_state["om_x"], st.session_state["om_y"] = [float(value) for value in data["motor_origin"]]
    if "output_origin" in data:
        st.session_state["ob_x"], st.session_state["ob_y"] = [float(value) for value in data["output_origin"]]

    performance = data.get("performance")
    if isinstance(performance, dict):
        for key in [
            "cylinder_axis_deg",
            "motor_speed_deg_s",
            "motor_torque_nm",
            "efficiency",
            "initial_region_ratio",
            "final_region_ratio",
            "singular_derivative_eps",
        ]:
            if key in performance:
                st.session_state[key] = float(performance[key])
        for key in OPTIONAL_PERFORMANCE_KEYS:
            if key in performance:
                set_optional_state(key, performance[key])

    interference = data.get("interference")
    if isinstance(interference, dict):
        for key in ["link_width_mm", "min_clearance_mm"]:
            if key in interference:
                st.session_state[key] = float(interference[key])


def current_config_payload() -> dict[str, object]:
    return {
        "lm": st.session_state["lm"],
        "lc": st.session_state["lc"],
        "lb": st.session_state["lb"],
        "motor_origin": [st.session_state["om_x"], st.session_state["om_y"]],
        "output_origin": [st.session_state["ob_x"], st.session_state["ob_y"]],
        "motor_start_deg": MOTOR_START_DEG,
        "motor_ccw_sweep_deg": st.session_state["motor_ccw_sweep_deg"],
        "theta_start_deg": st.session_state["theta_start_deg"],
        "theta_end_deg": st.session_state["theta_end_deg"],
        "theta_step_deg": st.session_state["theta_step_deg"],
        "direction": st.session_state["direction"],
        "assembly_mode": st.session_state["assembly_mode"],
        "performance": build_perf_config().__dict__,
        "interference": {
            "link_width_mm": st.session_state["link_width_mm"],
            "min_clearance_mm": st.session_state["min_clearance_mm"],
        },
    }


def save_current_config() -> None:
    required_keys = {
        "lm",
        "lc",
        "lb",
        "om_x",
        "om_y",
        "ob_x",
        "ob_y",
        "motor_ccw_sweep_deg",
        "theta_start_deg",
        "theta_end_deg",
        "theta_step_deg",
        "direction",
        "assembly_mode",
        "cylinder_axis_deg",
        "motor_speed_deg_s",
        "motor_torque_nm",
        "efficiency",
        "initial_region_ratio",
        "final_region_ratio",
        "link_width_mm",
        "min_clearance_mm",
    }
    if not required_keys.issubset(st.session_state):
        return
    try:
        LAST_CONFIG_PATH.write_text(
            json.dumps(current_config_payload(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        st.session_state["autosave_status"] = f"마지막 입력값을 저장하지 못했습니다: {exc}"


def restore_last_config_once() -> None:
    if st.session_state.get("last_config_restored"):
        return
    st.session_state["last_config_restored"] = True
    if not LAST_CONFIG_PATH.exists():
        return
    try:
        data = json.loads(LAST_CONFIG_PATH.read_text(encoding="utf-8"))
        apply_loaded_config(data)
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        st.session_state["autosave_status"] = f"마지막 입력값을 불러오지 못했습니다: {exc}"


def load_uploaded_config() -> None:
    uploaded = st.session_state.get("uploaded_config")
    if uploaded is None:
        return
    try:
        data = json.load(BytesIO(uploaded.getvalue()))
        apply_loaded_config(data)
        save_current_config()
        st.session_state["uploaded_config_status"] = ("success", "입력조건을 불러왔습니다. 입력조건 탭에서 확인 후 해석 실행을 누르세요.")
    except Exception as exc:
        st.session_state["uploaded_config_status"] = ("error", f"JSON을 읽을 수 없습니다: {exc}")


def run_single_analysis() -> None:
    sync_motor_angle_state()
    theta = angle_grid(
        st.session_state["theta_start_deg"],
        st.session_state["theta_end_deg"],
        st.session_state["theta_step_deg"],
        st.session_state["direction"],
    )
    kin_config = LinkageConfig(
        lm=st.session_state["lm"],
        lc=st.session_state["lc"],
        lb=st.session_state["lb"],
        motor_origin=(st.session_state["om_x"], st.session_state["om_y"]),
        output_origin=(st.session_state["ob_x"], st.session_state["ob_y"]),
        assembly_mode=st.session_state["assembly_mode"],
        closure_mode="virtual_closure",
    )
    kin = solve_positions(kin_config, theta)
    perf = analyze_performance(kin, build_perf_config())
    interference = analyze_interference(
        kin_config,
        kin,
        InterferenceConfig(
            link_width_mm=st.session_state["link_width_mm"],
            min_clearance_mm=st.session_state["min_clearance_mm"],
        ),
    )
    st.session_state["single"] = {"config": kin_config, "kin": kin, "perf": perf, "interference": interference}


init_default_state()
restore_last_config_once()
st.session_state.pop("assembly_adjustment_status", None)


tab_input, tab_single, tab_compare, tab_ai, tab_files = st.tabs(
    ["입력조건", "단일 설계안 해석", "설계안 비교", "AI 설계 코멘트", "결과 및 파일 저장"]
)

with tab_input:
    st.subheader("링크 치수")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.number_input("모터 링크 lm (mm)", min_value=0.1, key="lm")
    with c2:
        st.number_input("커플러 링크 lc (mm)", min_value=0.1, key="lc")
    with c3:
        st.number_input("출력 링크 lb (mm)", min_value=0.1, key="lb")

    st.subheader("회전축 위치")
    mode = st.radio("축 입력 방식", ["좌표 직접 입력", "모터축을 (0, 0)으로 두고 거리 입력"], horizontal=True)
    if mode == "좌표 직접 입력":
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.number_input("모터축 x (mm)", key="om_x")
        with c2:
            st.number_input("모터축 y (mm)", key="om_y")
        with c3:
            st.number_input("출력축 x (mm)", key="ob_x")
        with c4:
            st.number_input("출력축 y (mm)", key="ob_y")
    else:
        c1, c2 = st.columns(2)
        with c1:
            spacing_x = st.number_input("모터축-출력축 수평거리 (mm)", value=80.0)
        with c2:
            spacing_y = st.number_input("모터축-출력축 높이 차 (mm)", value=20.0)
        st.session_state["om_x"] = 0.0
        st.session_state["om_y"] = 0.0
        st.session_state["ob_x"] = spacing_x
        st.session_state["ob_y"] = spacing_y

    st.subheader("모터 작동조건")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.number_input("모터 반시계방향 회전량 (deg)", min_value=0.0, key="motor_ccw_sweep_deg")
    with c2:
        st.number_input("계산 간격 (deg)", min_value=0.05, key="theta_step_deg")
    with c3:
        st.number_input("모터 시작각 (deg)", value=MOTOR_START_DEG, disabled=True)
    with c4:
        st.text_input("회전 방향", value="반시계방향", disabled=True)
    sync_motor_angle_state()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.selectbox("조립 모드", ["open", "crossed"], key="assembly_mode")
    with c2:
        st.number_input("모터 입력토크 Tm (N·m)", min_value=0.0, key="motor_torque_nm")
    with c3:
        st.number_input("모터 각속도 (deg/s)", min_value=0.0, key="motor_speed_deg_s")
    with c4:
        st.number_input("기계 효율 eta", min_value=0.0, max_value=1.0, key="efficiency")

    st.subheader("마스터 실린더 및 목표")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.number_input("마스터 실린더 이동축 방향각 (deg)", key="cylinder_axis_deg")
        st.number_input("초기 구간 비율", min_value=0.01, max_value=1.0, key="initial_region_ratio")
    with c2:
        st.number_input("후반 구간 비율", min_value=0.01, max_value=1.0, key="final_region_ratio")
        optional_number("유압 작동 개시 스트로크 (mm)", 8.0, "actuation_stroke_mm")
    with c3:
        optional_number("실험 총스트로크 보정값 (mm)", None, "measured_total_stroke_mm")
        optional_number("요구 총스트로크 (mm)", 16.0, "required_total_stroke_mm")
        optional_number("목표 초기 응답시간 (s)", 0.15, "target_response_time_s")
    c1, c2 = st.columns(2)
    with c1:
        optional_number("목표 초기 평균속도 (mm/s)", None, "target_initial_speed_mm_s")
    with c2:
        optional_number("목표 후반 최소 출력힘 (N)", 600.0, "target_output_force_n")

    st.subheader("2D 간섭 검사")
    st.caption("링크 중심선, 링크 폭, 최소 여유간격만 사용하는 보수적 검사입니다. 실제 3D 형상 검토를 대체하지 않습니다.")
    c1, c2 = st.columns(2)
    with c1:
        st.number_input("링크 폭 또는 두께 (mm)", min_value=0.0, key="link_width_mm")
    with c2:
        st.number_input("최소 허용 여유간격 (mm)", min_value=0.0, key="min_clearance_mm")

    save_current_config()
    if "autosave_status" in st.session_state:
        st.warning(st.session_state["autosave_status"])

    if st.button("해석 실행", type="primary"):
        try:
            run_single_analysis()
            save_current_config()
            st.success("해석을 완료했습니다.")
        except Exception as exc:
            st.error(f"계산을 실행할 수 없습니다: {exc}")

with tab_single:
    if "single" not in st.session_state:
        st.info("입력조건 탭에서 값을 입력하고 해석 실행을 누르세요.")
    else:
        single = st.session_state["single"]
        kin = single["kin"]
        perf = single["perf"]
        interference = single["interference"]
        config = single["config"]

        if kin.messages:
            with st.expander("기구학 경고", expanded=not kin.all_valid):
                for msg in kin.messages[:20]:
                    st.warning(msg)
        if perf.messages:
            with st.expander("성능 계산 경고", expanded=True):
                for msg in perf.messages:
                    st.warning(msg)
        if interference.messages:
            with st.expander("간섭 검사 경고", expanded=True):
                for msg in interference.messages:
                    st.warning(msg)

        summary = perf.summary
        metrics = [
            ("구동 가능", "PASS" if summary.get("구동 가능") else "FAIL"),
            ("총 스트로크", f"{summary.get('총 스트로크 mm', float('nan')):.3f} mm"),
            (
                "응답시간",
                "미도달"
                if summary.get("유압 작동 개시 도달시간 s") is None
                else f"{summary.get('유압 작동 개시 도달시간 s'):.4f} s",
            ),
            ("초기 평균속도", f"{summary.get('초기 평균속도 mm/s', float('nan')):.3f} mm/s"),
            ("후반 최소힘", f"{summary.get('후반 최소 출력힘 N', float('nan')):.1f} N"),
            ("최종 힘", f"{summary.get('최종 출력힘 N', float('nan')):.1f} N"),
            ("간섭", "PASS" if interference.summary.get("간섭 없음") else "FAIL"),
            ("전체 목표", "PASS" if summary.get("전체 PASS") else "FAIL"),
        ]
        cols = st.columns(len(metrics))
        for col, (name, value) in zip(cols, metrics):
            col.metric(name, value)

        st.write("목표별 판정")
        st.dataframe(pd.DataFrame([summary.get("목표 판정", {})]), use_container_width=True)

        idx = st.slider("자세 확인용 모터각 인덱스", 0, len(kin.theta_deg) - 1, 0)
        st.plotly_chart(mechanism_figure(config, kin, idx, st.session_state["cylinder_axis_deg"]), use_container_width=True)

        frame = perf.dataframe
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                performance_figure(frame, "motor_angle_deg", "cylinder_displacement_mm", "모터각-실린더 변위", "변위 (mm)"),
                use_container_width=True,
            )
            st.plotly_chart(
                performance_figure(frame, "motor_angle_deg", "velocity_mm_s", "모터각-실린더 속도", "속도 (mm/s)"),
                use_container_width=True,
            )
        with c2:
            st.plotly_chart(
                performance_figure(frame, "motor_angle_deg", "dx_dtheta_mm_per_rad", "모터각-dx/dtheta", "mm/rad"),
                use_container_width=True,
            )
            st.plotly_chart(
                performance_figure(frame, "motor_angle_deg", "abs_force_n", "모터각-이론 출력힘", "힘 (N)"),
                use_container_width=True,
            )
        st.plotly_chart(
            performance_figure(frame, "elapsed_s", "cylinder_displacement_mm", "경과시간-실린더 변위", "변위 (mm)"),
            use_container_width=True,
        )

with tab_compare:
    st.subheader("여러 설계안 비교")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        lm_min = st.number_input("lm 최소", value=35.0)
        lm_max = st.number_input("lm 최대", value=55.0)
        lm_step = st.number_input("lm 간격", min_value=0.1, value=10.0)
    with c2:
        lc_min = st.number_input("lc 최소", value=70.0)
        lc_max = st.number_input("lc 최대", value=95.0)
        lc_step = st.number_input("lc 간격", min_value=0.1, value=12.5)
    with c3:
        lb_min = st.number_input("lb 최소", value=45.0)
        lb_max = st.number_input("lb 최대", value=65.0)
        lb_step = st.number_input("lb 간격", min_value=0.1, value=10.0)
    with c4:
        oy_min = st.number_input("출력축 y 최소", value=15.0)
        oy_max = st.number_input("출력축 y 최대", value=35.0)
        oy_step = st.number_input("출력축 y 간격", min_value=0.1, value=10.0)
    max_combos = st.number_input("최대 계산 조합 수", min_value=1, value=5000)
    search_config = SearchConfig(
        lm=RangeSpec(lm_min, lm_max, lm_step),
        lc=RangeSpec(lc_min, lc_max, lc_step),
        lb=RangeSpec(lb_min, lb_max, lb_step),
        output_y=RangeSpec(oy_min, oy_max, oy_step),
        output_x=st.session_state.get("ob_x", 80.0),
        assembly_mode=st.session_state.get("assembly_mode", "open"),
        theta_start_deg=st.session_state.get("theta_start_deg", MOTOR_START_DEG),
        theta_end_deg=st.session_state.get("theta_end_deg", st.session_state.get("motor_ccw_sweep_deg", 30.0)),
        theta_step_deg=st.session_state.get("theta_step_deg", 1.0),
        direction=st.session_state.get("direction", MOTOR_DIRECTION),
        max_combinations=int(max_combos),
    )
    try:
        st.caption(f"예상 조합 수: {estimate_combinations(search_config)}")
    except Exception as exc:
        st.warning(str(exc))
    if st.button("설계안 비교 실행"):
        try:
            st.session_state["comparison"] = run_search(
                search_config,
                build_perf_config(),
                InterferenceConfig(
                    link_width_mm=st.session_state.get("link_width_mm", 8.0),
                    min_clearance_mm=st.session_state.get("min_clearance_mm", 2.0),
                ),
            )
            st.success("비교 계산을 완료했습니다.")
        except Exception as exc:
            st.error(f"비교 계산 실패: {exc}")
    if "comparison" in st.session_state:
        comp = st.session_state["comparison"]
        filter_mode = st.selectbox(
            "필터",
            ["모든 설계안", "구동 가능한 설계안", "간섭 없는 설계안", "초기 응답시간 만족", "후반 출력힘 만족", "모든 목표 만족"],
        )
        shown = comp
        if filter_mode == "구동 가능한 설계안":
            shown = comp[comp["full_range_possible"]]
        elif filter_mode == "간섭 없는 설계안":
            shown = comp[comp["clearance_ok"] == True]
        elif filter_mode == "초기 응답시간 만족":
            shown = comp[comp["pass_detail"].str.contains("초기 응답시간:PASS", na=False)]
        elif filter_mode == "후반 출력힘 만족":
            shown = comp[comp["pass_detail"].str.contains("후반 출력힘:PASS", na=False)]
        elif filter_mode == "모든 목표 만족":
            shown = comp[comp["targets_pass"]]
        st.dataframe(shown, use_container_width=True)

with tab_ai:
    st.subheader("AI 설계 코멘트")
    api_key, model = openai_settings()
    if "single" not in st.session_state:
        st.info("단일 설계안 해석을 먼저 실행하면 AI가 현재 결과를 바탕으로 코멘트를 작성할 수 있습니다.")
    elif not api_key:
        st.warning("OPENAI_API_KEY가 설정되지 않았습니다. 배포할 때 Streamlit Secrets에 키를 넣어주세요.")
        st.code('OPENAI_API_KEY = "sk-..."\nOPENAI_MODEL = "gpt-5-mini"', language="toml")
    else:
        st.caption(f"사용 모델: {model}")
        ai_question = st.text_area(
            "질문",
            value="현재 설계가 목표를 만족하는지 요약하고, 우선 수정해야 할 치수를 제안해줘.",
            height=100,
        )
        if st.button("AI 코멘트 생성"):
            comparison = st.session_state.get("comparison")
            brief = build_design_brief(st.session_state["single"], comparison)
            with st.spinner("AI가 해석 결과를 검토하고 있습니다."):
                try:
                    st.session_state["ai_design_review"] = generate_design_review(
                        brief=brief,
                        question=ai_question,
                        api_key=api_key,
                        model=model,
                    )
                except Exception as exc:
                    st.error(f"AI 코멘트를 생성하지 못했습니다: {exc}")
        if "ai_design_review" in st.session_state:
            st.markdown(st.session_state["ai_design_review"])

with tab_files:
    st.subheader("결과 저장")
    if "single" in st.session_state:
        single = st.session_state["single"]
        kin_df = mechanism_dataframe(single["kin"])
        perf_df = single["perf"].dataframe
        int_df = single["interference"].dataframe
        merged = pd.concat(
            [
                kin_df,
                perf_df.drop(columns=["motor_angle_deg", "output_angle_deg", "coupler_angle_deg"], errors="ignore"),
                int_df.drop(columns=["motor_angle_deg"], errors="ignore"),
            ],
            axis=1,
        )
        st.download_button("단일 설계안 각도별 CSV", merged.to_csv(index=False).encode("utf-8-sig"), "single_analysis.csv", "text/csv")
        png = matplotlib_png(
            perf_df,
            "motor_angle_deg",
            "cylinder_displacement_mm",
            "motor angle - cylinder displacement",
            "displacement (mm)",
        )
        st.download_button("변위 그래프 PNG", png, "displacement.png", "image/png")
        config_payload = current_config_payload()
        st.download_button(
            "현재 입력조건 JSON",
            json.dumps(config_payload, ensure_ascii=False, indent=2).encode("utf-8"),
            "linkage_input.json",
            "application/json",
        )
    else:
        st.info("단일 해석을 먼저 실행하면 CSV/PNG/JSON을 내려받을 수 있습니다.")

    if "comparison" in st.session_state:
        comp = st.session_state["comparison"]
        st.download_button("설계안 비교 CSV", comp.to_csv(index=False).encode("utf-8-sig"), "design_comparison.csv", "text/csv")

    st.file_uploader("입력조건 JSON 불러오기", type=["json"], key="uploaded_config", on_change=load_uploaded_config)
    if "uploaded_config_status" in st.session_state:
        level, message = st.session_state["uploaded_config_status"]
        if level == "success":
            st.success(message)
        else:
            st.error(message)
