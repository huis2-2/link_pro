# 웹 배포 방법

이 프로젝트는 Streamlit 웹앱입니다. OpenAI API 키는 코드나 GitHub에 넣지 말고 배포 서비스의 Secret/Environment Variable에만 넣습니다.

## 가장 빠른 방법: Streamlit Community Cloud

1. https://share.streamlit.io 에 로그인합니다.
2. `Create app`을 누릅니다.
3. GitHub repo를 선택합니다.

```text
Repository: huis2-2/link_pro
Branch: main
Main file path: app.py
Python version: 3.12
```

4. Advanced settings의 Secrets에 아래처럼 입력합니다.

```toml
OPENAI_API_KEY = "sk-your-openai-api-key"
OPENAI_MODEL = "gpt-5-mini"
```

5. `Deploy`를 누르면 `*.streamlit.app` 주소가 생성됩니다.

## Render/Railway 같은 일반 호스팅

이 repo에는 `Procfile`이 포함되어 있어서 Python 웹 서비스로 배포할 수 있습니다.

Environment Variables에 아래 값을 넣습니다.

```text
OPENAI_API_KEY=sk-your-openai-api-key
OPENAI_MODEL=gpt-5-mini
```

서비스가 `$PORT`를 제공하면 `Procfile`의 Streamlit 실행 명령이 그 포트를 사용합니다.

## 확인

배포 후 앱에서 `입력조건` 탭의 값을 입력하고 `해석 실행`을 누른 다음, `AI 설계 코멘트` 탭에서 코멘트 생성을 실행합니다.
