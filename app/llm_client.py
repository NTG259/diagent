"""Optional LLM rewriting of the extractive answer (Ollama or Gemini).

Returns None when LLM_PROVIDER=none or on any error, so the system degrades
gracefully to the extractive, citation-preserving answer.
"""
from __future__ import annotations

import logging

import httpx

from app import config

log = logging.getLogger(__name__)

PROMPT = """Bạn là trợ lý giáo dục sức khỏe về đái tháo đường. Chỉ dùng thông tin trong NGỮ CẢNH.
Viết lại thành câu trả lời tiếng Việt mạch lạc, giữ nguyên các ký hiệu trích dẫn [n].
Không đưa ra liều thuốc, không chẩn đoán. Nếu ngữ cảnh không đủ, nói rõ là không đủ thông tin.

CÂU HỎI: {q}

NGỮ CẢNH:
{ctx}

QUAN HỆ ĐỒ THỊ TRI THỨC:
{facts}
"""


def rewrite(question: str, context: str, facts: list[str]) -> str | None:
    if config.LLM_PROVIDER == "none" or not context:
        return None
    prompt = PROMPT.format(q=question, ctx=context, facts="\n".join(facts) or "(không có)")
    try:
        if config.LLM_PROVIDER == "ollama":
            r = httpx.post(f"{config.OLLAMA_URL}/api/generate", timeout=60,
                           json={"model": config.OLLAMA_MODEL, "prompt": prompt, "stream": False})
            r.raise_for_status()
            return r.json()["response"].strip()
        if config.LLM_PROVIDER == "gemini" and config.GEMINI_API_KEY:
            url = (f"https://generativelanguage.googleapis.com/v1beta/models/{config.GEMINI_MODEL}"
                   f":generateContent?key={config.GEMINI_API_KEY}")
            r = httpx.post(url, timeout=60, json={"contents": [{"parts": [{"text": prompt}]}]})
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as exc:  # noqa: BLE001 - fall back to extractive answer
        log.warning("LLM rewrite failed: %s", exc)
    return None
