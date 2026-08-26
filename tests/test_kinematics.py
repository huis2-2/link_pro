import numpy as np

from kinematics import LinkageConfig, adjust_lengths_for_assembly, angle_grid, solve_positions


def test_circle_closure_residual_is_small_for_valid_range():
    theta = angle_grid(210, 180, 1, "cw")
    config = LinkageConfig(
        lm=40,
        lc=90,
        lb=60,
        motor_origin=(0, 0),
        output_origin=(80, 20),
        assembly_mode="open",
    )
    result = solve_positions(config, theta)
    assert np.all(result.valid)
    assert np.nanmax(result.residual_mm) < 1.0e-5


def test_impossible_linkage_is_reported_invalid():
    theta = np.array([0.0])
    config = LinkageConfig(
        lm=10,
        lc=10,
        lb=10,
        motor_origin=(0, 0),
        output_origin=(200, 0),
        assembly_mode="open",
    )
    result = solve_positions(config, theta)
    assert not result.valid[0]
    assert result.messages


def test_virtual_closure_keeps_experimental_linkage_solvable():
    theta = angle_grid(0, 148, 1, "ccw")
    config = LinkageConfig(
        lm=45,
        lc=83,
        lb=55,
        motor_origin=(0, 0),
        output_origin=(140, 50),
        assembly_mode="crossed",
        closure_mode="virtual_closure",
    )
    result = solve_positions(config, theta)

    assert result.all_valid
    assert np.nanmax(result.residual_mm) > 0.0
    assert result.messages


def test_open_and_crossed_choose_different_initial_branch():
    theta = np.array([210.0])
    common = dict(lm=40, lc=90, lb=60, motor_origin=(0, 0), output_origin=(80, 20))
    open_result = solve_positions(LinkageConfig(**common, assembly_mode="open"), theta)
    crossed_result = solve_positions(LinkageConfig(**common, assembly_mode="crossed"), theta)
    assert open_result.valid[0]
    assert crossed_result.valid[0]
    assert not np.allclose(open_result.joint_b[0], crossed_result.joint_b[0])


def test_adjust_lengths_for_assembly_makes_full_angle_range_valid():
    theta = angle_grid(0, 148, 10, "ccw")
    adjustment = adjust_lengths_for_assembly(
        lm=45,
        lc=83,
        lb=55,
        motor_origin=(0, 0),
        output_origin=(140, 50),
        theta_deg=theta,
    )

    config = LinkageConfig(
        lm=45,
        lc=adjustment.lc,
        lb=adjustment.lb,
        motor_origin=(0, 0),
        output_origin=(140, 50),
        assembly_mode="open",
    )
    result = solve_positions(config, theta)

    assert adjustment.adjusted
    assert result.all_valid


def test_equal_radii_can_assemble_when_circle_centers_coincide():
    theta = np.array([0.0])
    config = LinkageConfig(
        lm=10,
        lc=20,
        lb=20,
        motor_origin=(0, 0),
        output_origin=(10, 0),
        assembly_mode="open",
    )
    result = solve_positions(config, theta)

    assert result.valid[0]
