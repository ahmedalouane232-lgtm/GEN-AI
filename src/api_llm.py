"""
High-Level LLM API client for uncertainty-triggered escalation and LLM-as-a-Judge.

Supports OpenAI, Google Gemini, Mistral, OpenRouter, and Ollama Cloud endpoints.
API keys are loaded exclusively from environment variables / `.env` (never hardcoded).
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import requests

from src.config import AppConfig, JUDGE_PROMPT_TEMPLATE

logger = logging.getLogger(__name__)


class HighLevelAPIClient:
    """Unified REST client for escalating uncertain questions to a high-level API LLM."""

    def __init__(
        self,
        provider: str = "gemini",
        api_key: str = "",
        model_name: str = "gemini-3.5-flash-lite",
        base_url: str = "",
        ollama_base_url: str = "http://127.0.0.1:11434",
        timeout: int = 60,
    ) -> None:
        self.provider = provider.strip().lower()
        self.api_key = api_key.strip()
        self.model_name = model_name.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.ollama_base_url = ollama_base_url.strip().rstrip("/")
        self.timeout = timeout

    @classmethod
    def from_config(cls, config: AppConfig) -> "HighLevelAPIClient":
        return cls(
            provider=config.api_provider,
            api_key=config.api_key,
            model_name=config.api_model_name,
            base_url=config.api_base_url,
            ollama_base_url=config.ollama_base_url,
        )

    @property
    def display_name(self) -> str:
        return f"{self.provider.upper()} ({self.model_name})"

    def _validate_api_key(self) -> None:
        if self.provider != "ollama_cloud" and (
            not self.api_key or self.api_key == "your_api_key_here"
        ):
            raise ValueError(
                f"Missing API_KEY for provider '{self.provider}'. "
                "Please set API_KEY in your .env file (excluded by .gitignore)."
            )

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = "Answer the user's question accurately and concisely.",
        temperature: float = 0.1,
        max_tokens: int = 128,
    ) -> str:
        """Send a prompt to the configured high-level API model and return its text answer."""
        self._validate_api_key()

        if self.provider == "gemini":
            return self._call_gemini(prompt, system_prompt, temperature, max_tokens)
        if self.provider == "ollama_cloud":
            return self._call_ollama_cloud(prompt, system_prompt, temperature, max_tokens)
        return self._call_openai_compatible(prompt, system_prompt, temperature, max_tokens)

    def answer_question(self, question: str) -> str:
        """Escalate a factual question to the high-level API LLM."""
        user_prompt = (
            "Answer the following question accurately and concisely (1-2 sentences maximum).\n"
            f"Question: {question}"
        )
        return self.generate(
            prompt=user_prompt,
            system_prompt="You are a reliable, accurate factual assistant.",
            temperature=0.1,
            max_tokens=120,
        ).strip()

    def judge_correctness(
        self,
        question: str,
        predicted_answer: str,
        reference_aliases: Sequence[str],
    ) -> bool:
        """
        Extension Option 1 (LLM-as-a-Judge, Figure 7 of EACL 2026 paper):
        Use the high-level API LLM to judge semantic equivalence against TriviaQA ground truth.
        """
        formatted_refs = ", ".join(reference_aliases[:10])
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            question=question,
            correct_answers=formatted_refs,
            predicted_answer=predicted_answer,
        )
        verdict = self.generate(
            prompt=prompt,
            system_prompt="You are a strict factual evaluation judge. Answer only yes or no.",
            temperature=0.0,
            max_tokens=10,
        ).strip().lower()
        return verdict.startswith("yes") or ("yes" in verdict[:12] and "no" not in verdict[:12])

    def _call_gemini(
        self,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> str:
        base = self.base_url or "https://generativelanguage.googleapis.com/v1beta"
        url = f"{base}/models/{self.model_name}:generateContent"
        payload: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        resp = requests.post(
            url,
            params={"key": self.api_key},
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini API returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts).strip()

    def _call_openai_compatible(
        self,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> str:
        default_urls = {
            "openai": "https://api.openai.com/v1",
            "mistral": "https://api.mistral.ai/v1",
            "openrouter": "https://openrouter.ai/api/v1",
        }
        base = self.base_url or default_urls.get(self.provider, "https://api.openai.com/v1")
        url = f"{base}/chat/completions"

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(
                f"{self.provider.upper()} API error ({resp.status_code}): {resp.text[:300]}"
            )
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    def _call_ollama_cloud(
        self,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> str:
        url = f"{self.ollama_base_url}/api/chat"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"Ollama Cloud error ({resp.status_code}): {resp.text[:300]}")
        return resp.json().get("message", {}).get("content", "").strip()
