import numpy as np

from interference import InterferenceConfig, analyze_interference
from kinematics import LinkageConfig, solve_positions


def test_interference_reports_close_non_adjacent_links():
    theta = np.array([60.0])
    config = LinkageConfig(
        lm=100,
        lc=100,
        lb=100,
        motor_origin=(0, 0),
        output_origin=(100, 0),
        assembly_mode="open",
    )
    kin = solve_positions(config, theta)
    result = analyze_interference(config, kin, InterferenceConfig(link_width_mm=10, min_clearance_mm=2))
    assert "간섭 없음" in result.summary
    assert result.dataframe.columns.tolist()
