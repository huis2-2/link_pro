# link_pro 작업 가이드

## 프로그램 개요

`link_pro`는 Python과 Streamlit으로 만든 평면 4절 링크 브레이크 액추에이터 해석 프로그램입니다. 사용자는 링크 길이, 모터축/출력축 위치, 모터 회전량, 토크, 속도, 마스터 실린더 방향, 간섭 허용값을 입력하고 다음 작업을 수행할 수 있습니다.

- 단일 4절 링크 설계안의 자세, 변위, 속도, 이론 출력힘 계산
- 여러 링크 길이 조합의 그리드 비교
- 링크 중심선 기반 2D 간섭/여유간격 검사
- CSV, PNG, JSON 결과 저장
- OpenAI API 기반 AI 설계 코멘트 생성

실행 진입점은 `app.py`이며, Streamlit 탭은 `입력조건`, `단일 해석`, `설계안 비교`, `AI 설계 코멘트`, `파일` 흐름으로 구성됩니다.

## 파일 역할

- `app.py`: Streamlit 화면, 입력 상태 관리, 단일 해석/비교 실행, 다운로드 UI
- `kinematics.py`: 4절 링크 위치 해석, 조립 가능성, 폐루프 오차, 분기 선택
- `performance.py`: 실린더 변위, 변위비, 속도, 힘, 응답시간, 목표 판정 계산
- `interference.py`: 링크 중심선과 축 사이의 2D 거리 기반 간섭 검사
- `optimizer.py`: 여러 설계 조합을 순회하며 성능/간섭 결과를 표로 비교
- `visualization.py`: Plotly/Matplotlib 그래프 생성
- `ai_assistant.py`: OpenAI API로 설계 코멘트 생성
- `tests/`: 기구학, 성능 단위 변환, 간섭 검사 테스트

## 좌표계와 입력 단위

전역 좌표계는 `+x` 오른쪽, `+y` 위쪽입니다. 화면 입력 각도는 deg 단위이지만, 삼각함수와 미분 계산은 rad 단위를 사용합니다.

- 모터축: `Om = (om_x, om_y)`
- 출력축: `Ob = (ob_x, ob_y)`
- 모터 링크 길이: `lm`
- 커플러 링크 길이: `lc`
- 출력 링크 길이: `lb`
- 모터 입력각: `theta`
- 마스터 실린더 축 방향각: `gamma`

## 4절 링크 위치 해석 메커니즘

모터 링크 끝점 `A`는 모터축 `Om`에서 길이 `lm`만큼 회전한 점입니다.

```text
A(theta) = Om + lm [cos(theta), sin(theta)]
```

커플러와 출력 링크가 만나는 조인트 `B`는 두 원의 교점으로 계산합니다.

```text
|B - A|  = lc
|B - Ob| = lb
```

두 원의 중심 거리 `d = |Ob - A|`에 대해 교점 계산은 다음 구조를 따릅니다.

```text
ex = (Ob - A) / d
a  = (lc^2 - lb^2 + d^2) / (2d)
h  = sqrt(lc^2 - a^2)
n  = [-ex_y, ex_x]
B  = A + a ex +/- h n
```

첫 계산점에서는 `assembly_mode`에 따라 `open` 또는 `crossed` 분기를 선택합니다. 이후 계산점에서는 직전 `B` 위치에 가장 가까운 교점을 선택해 갑작스러운 branch jumping을 줄입니다. 출력 링크 각도 변화가 `branch_jump_limit_deg`보다 크면 branch jumping 의심 경고를 남깁니다.

폐루프 오차는 실제 계산된 조인트가 링크 길이를 얼마나 만족하는지의 최대 오차입니다.

```text
residual = max(abs(|B - A| - lc), abs(|B - Ob| - lb))
```

`closure_mode="strict"`에서는 두 원이 만나지 않으면 해당 각도를 invalid로 처리합니다. `closure_mode="virtual_closure"`에서는 실험적 비교를 위해 두 원이 만나지 않는 경우에도 최소 오차가 되는 가상 조립점을 만들어 계산을 이어갑니다.

각 링크의 자세각은 `atan2`로 구합니다.

```text
coupler_angle = atan2(B_y - A_y,  B_x - A_x)
output_angle  = atan2(B_y - Ob_y, B_x - Ob_x)
```

## 성능 계산 수식

마스터 실린더 이동축 단위벡터 `e`는 입력 방향각 `gamma`로 정의합니다.

```text
e = [cos(gamma), sin(gamma)]
```

실린더 변위는 첫 유효 조인트 위치 `B0`에서 현재 `B(theta)`까지의 이동량을 축 방향으로 정사영한 값입니다.

```text
x(theta) = (B(theta) - B0) dot e
```

측정된 총 스트로크가 입력되면 계산 변위를 실측값에 맞추기 위해 보정계수 `s`를 곱합니다.

```text
s = measured_total_stroke / raw_total_stroke
x_corrected = s x
```

변위비는 rad 단위 모터각에 대한 수치 미분입니다.

```text
dx/dtheta = gradient(x, theta_rad)
```

모터 각속도는 deg/s 입력값을 rad/s로 바꿉니다.

```text
omega = motor_speed_deg_s * pi / 180
elapsed_time = abs(theta_rad - theta_rad_start) / omega
```

실린더 속도는 변위비와 모터 각속도의 곱입니다.

```text
v_out = (dx/dtheta) omega
```

이론 출력힘은 입력 토크와 변위비로 계산합니다. 입력 토크 `Tm`은 N m로 받으므로 N mm로 바꾸기 위해 `1000`을 곱합니다.

```text
F_out = eta * Tm * 1000 / (dx/dtheta)
```

`abs(dx/dtheta) < singular_derivative_eps`인 구간은 특이점 접근으로 표시하고, 이론상 무한대로 커지는 힘 값을 표시하지 않습니다.

응답시간은 목표 작동 스트로크에 처음 도달하는 시점을 선형 보간으로 계산합니다.

```text
t_cross = t0 + (target - x0) * (t1 - t0) / (x1 - x0)
```

초기 속도와 후반 힘 판정은 전체 스트로크 중 사용자가 지정한 초기/후반 비율 구간을 기준으로 계산합니다.

## 2D 간섭 검사 메커니즘

간섭 검사는 실제 3D CAD 판정이 아니라 링크 중심선 기반의 보수적 2D 검사입니다.

- 모터 링크 중심선: `Om - A`
- 커플러 링크 중심선: `A - B`
- 출력 링크 중심선: `Ob - B`
- 링크-링크 허용거리: `link_width_mm + min_clearance_mm`
- 축-링크 허용거리: `link_width_mm / 2 + min_clearance_mm`

점-선분 거리는 선분 위 최근접점을 투영해서 구합니다.

```text
t = clamp(dot(P - S0, S1 - S0) / |S1 - S0|^2, 0, 1)
closest = S0 + t (S1 - S0)
distance = |P - closest|
```

선분-선분 거리는 각 끝점에서 반대 선분까지의 점-선분 거리 중 최솟값을 사용합니다. 계산된 최소 거리 중 하나라도 허용거리보다 작으면 해당 각도를 간섭으로 표시합니다.

## 설계안 비교 메커니즘

`optimizer.py`는 `lm`, `lc`, `lb`, `output_y` 범위를 `RangeSpec`으로 만든 뒤 모든 조합을 순회합니다.

```text
total = len(lm_values) * len(lc_values) * len(lb_values) * len(output_y_values)
```

조합 수가 `max_combinations`를 넘으면 계산을 중단합니다. 각 조합마다 `solve_positions`, `analyze_performance`, `analyze_interference`를 실행하고 총 스트로크, 응답시간, 초기 속도, 후반 힘, 특이점 접근, 간섭 여부, 목표 PASS/FAIL을 한 행으로 정리합니다.

## 실행 명령어

```powershell
cd C:\Pyclub\link_pro
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## 테스트

```powershell
pytest
```

테스트는 벡터 폐루프 오차, 조립 불가능 조건, 가상 조립점, open/crossed 분기, deg/rad 및 N m/N mm 단위 변환, 실측 스트로크 보정, 간섭 검사 결과 형식을 확인합니다.

## 개발 규칙

- 민감한 값은 `.env` 또는 `.streamlit/secrets.toml`에만 저장하고 Git에 올리지 않습니다.
- OpenAI API 키는 `.streamlit/secrets.toml` 또는 배포 환경의 `OPENAI_API_KEY`로 설정합니다.
- 새 패키지를 추가하면 `requirements.txt`를 함께 업데이트합니다.
- 큰 구조 변경 전에는 기존 파일 내용을 먼저 확인합니다.
- 계산식 변경 시에는 `tests/`에 단위 변환, 부호, 특이점, 조립 가능성 관련 테스트를 추가하거나 갱신합니다.
- 이 프로그램은 평면 2D 해석 도구입니다. 실제 부품 간섭, 강성, 마찰, 베어링 유격, 3D 형상 검증은 별도 CAD/해석으로 확인해야 합니다.
