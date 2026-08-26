"""OpenAI-backed design review helpers for the Streamlit app."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


DEFAULT_OPENAI_MODEL = "gpt-5-mini"


def _load_local_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(Path(__file__).with_name(".env"))


def _secret_value(name: str) -> str | None:
    _load_local_env()
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    if value:
        return str(value)
    return os.getenv(name)


def openai_settings() -> tuple[str | None, str]:
    api_key = _secret_value("OPENAI_API_KEY")
    model = _secret_value("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
    return api_key, model


def _format_number(value: Any, digits: int = 4) -> str:
    if value is None:
        return "None"
    try:
        if pd.isna(value):
            return "NaN"
    except TypeError:
        pass
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _format_mapping(mapping: dict[str, Any], *, limit: int | None = None) -> str:
    items = list(mapping.items())
    if limit is not None:
        items = items[:limit]
    return "\n".join(f"- {key}: {_format_number(value)}" for key, value in items)


def build_design_brief(single: dict[str, Any], comparison: pd.DataFrame | None = None) -> str:
    config = single["config"]
    perf = single["perf"]
    interference = single["interference"]

    lines = [
        "4-bar brake actuator design analysis data",
        "",
        "Geometry",
        f"- motor link lm mm: {_format_number(config.lm)}",
        f"- coupler link lc mm: {_format_number(config.lc)}",
        f"- output link lb mm: {_format_number(config.lb)}",
        f"- motor origin mm: {config.motor_origin}",
        f"- output origin mm: {config.output_origin}",
        f"- assembly mode: {config.assembly_mode}",
        "",
        "Performance summary",
        _format_mapping(perf.summary),
        "",
        "Interference summary",
        _format_mapping(interference.summary),
    ]

    if perf.messages:
        lines.extend(["", "Performance warnings", *[f"- {msg}" for msg in perf.messages[:8]]])
    if interference.messages:
        lines.extend(["", "Interference warnings", *[f"- {msg}" for msg in interference.messages[:8]]])

    if comparison is not None and not comparison.empty:
        top = comparison.head(5).copy()
        lines.extend(
            [
                "",
                "Top comparison rows as CSV",
                top.to_csv(index=False),
            ]
        )

    return "\n".join(lines)


def generate_design_review(
    *,
    brief: str,
    question: str,
    api_key: str,
    model: str,
) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model,
        instructions=(
            "You are a mechanical design reviewer. Explain in Korean. "
            "Use the supplied numeric analysis only; do not invent measurements. "
            "Give concise, practical next actions for a 4-bar brake actuator."
        ),
        input=(
            f"{brief}\n\n"
            "User question:\n"
            f"{question.strip() or '현재 설계 결과를 요약하고 개선 방향을 제안해줘.'}"
        ),
        max_output_tokens=900,
    )
    return response.output_text
