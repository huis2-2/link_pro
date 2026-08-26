import numpy as np

from kinematics import KinematicsResult, LinkageConfig, angle_grid, solve_positions
from performance import PerformanceConfig, analyze_performance


def _sample_result():
    theta = angle_grid(210, 180, 1, "cw")
    config = LinkageConfig(
        lm=40,
        lc=90,
        lb=60,
        motor_origin=(0, 0),
        output_origin=(80, 20),
        assembly_mode="open",
    )
    return solve_positions(config, theta)


def test_performance_uses_rad_s_and_nm_to_nmm_units():
    kin = _sample_result()
    perf = analyze_performance(
        kin,
        PerformanceConfig(
            cylinder_axis_deg=0,
            motor_speed_deg_s=180,
            motor_torque_nm=8,
            efficiency=1.0,
        ),
    )
    frame = perf.dataframe
    i = int(np.where(np.isfinite(frame["force_n"]))[0][0])
    expected_force = 8000.0 / frame.loc[i, "dx_dtheta_mm_per_rad"]
    assert np.isclose(frame.loc[i, "force_n"], expected_force)
    expected_velocity = frame.loc[i, "dx_dtheta_mm_per_rad"] * np.radians(180)
    assert np.isclose(frame.loc[i, "velocity_mm_s"], expected_velocity)


def test_response_time_returns_none_when_stroke_not_reached():
    kin = _sample_result()
    perf = analyze_performance(
        kin,
        PerformanceConfig(
            cylinder_axis_deg=0,
            motor_speed_deg_s=180,
            motor_torque_nm=8,
            efficiency=0.9,
            actuation_stroke_mm=10_000,
        ),
    )
    assert perf.summary["유압 작동 개시 도달시간 s"] is None
    assert perf.messages


def test_toward_reference_mode_counts_pull_motion_as_positive():
    kin = KinematicsResult(
        theta_deg=np.array([0.0, 1.0]),
        theta_rad=np.radians(np.array([0.0, 1.0])),
        motor_a=np.zeros((2, 2)),
        joint_b=np.array([[10.0, 0.0], [8.0, 0.0]]),
        coupler_angle_deg=np.zeros(2),
        output_angle_deg=np.zeros(2),
        residual_mm=np.zeros(2),
        valid=np.array([True, True]),
        singular=np.array([False, False]),
        branch_jump=np.array([False, False]),
        messages=[],
    )
    perf = analyze_performance(
        kin,
        PerformanceConfig(
            cylinder_axis_deg=0,
            motor_speed_deg_s=1,
            motor_torque_nm=1,
            efficiency=1.0,
            positive_displacement_mode="toward_reference",
            positive_reference_point=(0.0, 0.0),
        ),
    )

    assert np.allclose(perf.dataframe["cylinder_displacement_mm"], [0.0, 2.0])
    assert perf.summary["총 스트로크 mm"] == 2.0


def test_measured_total_stroke_scales_linkage_displacement():
    kin = KinematicsResult(
        theta_deg=np.array([0.0, 90.0]),
        theta_rad=np.radians(np.array([0.0, 90.0])),
        motor_a=np.zeros((2, 2)),
        joint_b=np.array([[0.0, 0.0], [60.0, 0.0]]),
        coupler_angle_deg=np.zeros(2),
        output_angle_deg=np.zeros(2),
        residual_mm=np.zeros(2),
        valid=np.array([True, True]),
        singular=np.array([False, False]),
        branch_jump=np.array([False, False]),
        messages=[],
    )
    perf = analyze_performance(
        kin,
        PerformanceConfig(
            cylinder_axis_deg=0,
            motor_speed_deg_s=90,
            motor_torque_nm=1,
            efficiency=1.0,
            measured_total_stroke_mm=12.0,
        ),
    )

    assert np.isclose(perf.summary["총 스트로크 mm"], 12.0)
    assert np.isclose(perf.summary["보정 전 총 스트로크 mm"], 60.0)
    assert np.isclose(perf.summary["스트로크 보정계수"], 0.2)
    assert np.allclose(perf.dataframe["cylinder_displacement_mm"], [0.0, 12.0])


def test_target_output_force_uses_conservative_final_region_force():
    kin = KinematicsResult(
        theta_deg=np.array([0.0, 57.2958, 114.5916, 171.8874]),
        theta_rad=np.array([0.0, 1.0, 2.0, 3.0]),
        motor_a=np.zeros((4, 2)),
        joint_b=np.array([[0.0, 0.0], [10.0, 0.0], [10.1, 0.0], [10.2, 0.0]]),
        coupler_angle_deg=np.zeros(4),
        output_angle_deg=np.zeros(4),
        residual_mm=np.zeros(4),
        valid=np.array([True, True, True, True]),
        singular=np.array([False, False, False, False]),
        branch_jump=np.array([False, False, False, False]),
        messages=[],
    )
    perf = analyze_performance(
        kin,
        PerformanceConfig(
            cylinder_axis_deg=0,
            motor_speed_deg_s=1,
            motor_torque_nm=1,
            efficiency=1.0,
            target_output_force_n=500,
            final_region_ratio=1.0,
        ),
    )

    assert perf.summary["후반 최대 출력힘 N"] > 500
    assert perf.summary["후반 최소 출력힘 N"] < 500
    assert perf.summary["목표 판정"]["후반 출력힘"] is False
    assert any("스파이크" in message for message in perf.messages)
