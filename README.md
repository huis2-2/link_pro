# 4절 링크 브레이크 액추에이터 해석 프로그램

2026학년도 캡스톤 링크 계산 프로젝트입니다.

Python과 Streamlit으로 만든 평면 4절 링크 기구학/성능 해석 도구입니다. 모터 링크, 커플러 링크, 출력 링크, 회전축 위치, 모터 구동 조건, 마스터 실린더 방향을 화면에서 입력하고 단일 설계안 해석과 여러 설계안 비교를 실행할 수 있습니다.

OpenAI API 키를 설정하면 해석 결과를 바탕으로 AI 설계 코멘트를 생성할 수 있습니다.

## 설치

```powershell
cd C:\Pyclub\link_pro
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## OpenAI 키 설정

로컬 실행에서는 `.env` 또는 `.streamlit/secrets.toml` 파일을 만들고 아래 값을 넣습니다. 이 파일들은 Git에 올리지 않습니다.

`.env` 예시:

```text
OPENAI_API_KEY=sk-your-openai-api-key
OPENAI_MODEL=gpt-5-mini
```

`.streamlit/secrets.toml` 예시:

```toml
OPENAI_API_KEY = "sk-your-openai-api-key"
OPENAI_MODEL = "gpt-5-mini"
```

## 실행

```powershell
streamlit run app.py
```

브라우저에서 터미널에 표시되는 `http://localhost:8501` 주소로 접속합니다.

## 파일 구성

- `app.py`: Streamlit 사용자 화면
- `ai_assistant.py`: OpenAI API 기반 설계 코멘트 생성
- `kinematics.py`: 4절 링크 위치, 각도, 폐루프 오차 계산
- `performance.py`: 변위비, 속도, 이론 출력힘, 응답시간 계산
- `optimizer.py`: 여러 링크 조합의 그리드 비교
- `interference.py`: 2D 링크 중심선 기반 간섭/여유간격 검사
- `visualization.py`: 링크 자세와 성능 그래프 생성
- `tests/test_kinematics.py`: 기구학 검증 테스트
- `tests/test_performance.py`: 단위 변환과 성능 계산 테스트

## 계산 방법

전역 좌표계는 `+x` 오른쪽, `+y` 위쪽입니다. 각도는 화면에서는 deg로 입력하고 내부 계산과 미분은 rad를 사용합니다.

모터 링크 끝점 `A`는 다음 식으로 계산합니다.

```text
A = Om + lm [cos(theta), sin(theta)]
```

출력 링크 끝점 `B`는 중심 `A`, 반지름 `lc`인 원과 중심 `Ob`, 반지름 `lb`인 원의 교점으로 구합니다. 첫 계산점은 `open` 또는 `crossed` 조립 모드로 선택하고, 이후 계산점은 직전 `B` 위치에 가장 가까운 교점을 선택해 branch jumping을 줄입니다.

마스터 실린더 변위는 사용자가 입력한 이동축 단위벡터 `e`에 대해 다음처럼 계산합니다.

```text
x(theta) = (B(theta) - B_start) dot e
```

변위비 `dx/dtheta`는 `numpy.gradient`로 계산하며 `theta`는 rad 단위입니다. 모터 속도는 deg/s 입력값을 rad/s로 변환합니다.

```text
vout = (dx/dtheta) * omega
Fout = eta * Tm / (dx/dtheta)
```

힘 계산은 `Tm`을 N·mm로 변환하고 `dx/dtheta`를 mm/rad로 사용합니다. `dx/dtheta`가 0에 가까운 구간은 특이점 접근으로 표시하고 이론 힘을 무리하게 큰 값으로 고정하지 않습니다. 후반 출력힘 판정은 순간 피크에 덜 흔들리도록 후반 구간의 최소 출력힘을 기준으로 하며, 최대/중앙/최종 출력힘은 별도로 함께 표시합니다.

## 사용상 주의

- 이 프로그램은 평면 2D 기구학 해석 도구입니다. 간섭 검사는 링크 중심선, 링크 폭, 최소 여유간격만 사용합니다. 실제 부품의 두께, 축단차, 베어링, 간섭 회피 형상 같은 3D 정보가 없으면 물리적 간섭 판정은 제한적입니다.
- 기본값은 예시일 뿐이며 특정 링크 길이를 코드에 고정하지 않습니다.
- 예상과 다른 결과가 나오면 각도 기준, 회전 방향, 조립 모드, 실린더 변위 방향, 단위 변환, 입력 범위를 먼저 확인하세요.
- 설계안 비교 조합 수가 너무 많으면 계산 시간이 길어지므로 앱에서 최대 조합 수를 제한합니다.

## 검증

```powershell
pytest
```

테스트는 벡터 폐루프 오차, 조립 불가능 조건, open/crossed 분기 선택, deg/rad 및 N·m/N·mm 변환, 간섭 검사 결과 형식을 확인합니다.

## GitHub 및 Streamlit Cloud 배포

1. GitHub repo에 이 폴더를 올립니다.
2. Streamlit Community Cloud에서 새 앱을 만들고 entrypoint를 `app.py`로 지정합니다.
3. Advanced settings의 Secrets에 위 `OPENAI_API_KEY`, `OPENAI_MODEL` 값을 넣습니다.
4. 배포 후 앱의 `AI 설계 코멘트` 탭에서 단일 해석 결과를 OpenAI로 검토할 수 있습니다.

자세한 배포 절차는 [DEPLOY.md](DEPLOY.md)를 참고하세요.
