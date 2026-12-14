"""OpenRouter API client with retry logic and optional thinking-mode support."""

import json
import os
import time
import logging
from typing import Optional

from openai import OpenAI, APIError, RateLimitError, APITimeoutError

logger = logging.getLogger(__name__)


class OpenRouterClient:
    """Thin wrapper around the OpenAI-compatible OpenRouter endpoint."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        log_requests: bool = False,
    ):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key not found. "
                "Set the OPENROUTER_API_KEY environment variable or pass api_key=."
            )
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=base_url,
            timeout=timeout,
        )
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.log_requests = log_requests

    # ------------------------------------------------------------------
    def complete(
        self,
        model_id: str,
        system_prompt: str,
        user_message: str,
        temperature: float = 1.0,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
        thinking_budget: int = 8000,
    ) -> tuple[str, dict]:
        """
        Send a chat completion and return (text, usage) where usage is a dict
        with keys: prompt_tokens, completion_tokens, total_tokens.

        Parameters
        ----------
        enable_thinking : bool
            When True, attempt to enable native chain-of-thought / thinking for
            models that support it (Claude extended thinking, Gemini thinking
            budget, Grok/Qwen reasoning mode).  OpenRouter forwards the relevant
            provider-specific parameters.
        thinking_budget : int
            Token budget for native thinking (used when enable_thinking=True).
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ]

        kwargs: dict = {
            "model":       model_id,
            "messages":    messages,
            "temperature": temperature,
            "max_tokens":  max_tokens,
        }

        if enable_thinking:
            # Claude extended thinking (passed through by OpenRouter)
            kwargs["extra_body"] = {
                "thinking": {
                    "type": "enabled",
                    "budget_tokens": thinking_budget,
                }
            }

        if self.log_requests:
            print("\n" + "="*60)
            print("REQUEST TO OPENROUTER")
            print("="*60)
            print(json.dumps(kwargs, indent=2))
            print("="*60 + "\n")

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(**kwargs)
                text  = response.choices[0].message.content or ""
                usage = {}
                if response.usage:
                    usage = {
                        "prompt_tokens":     response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens":      response.usage.total_tokens,
                    }
                return text, usage
            except RateLimitError as exc:
                wait = self.retry_delay * (attempt + 1) * 2
                logger.warning("Rate-limited (attempt %d/%d). Waiting %.1fs: %s",
                               attempt + 1, self.max_retries, wait, exc)
                time.sleep(wait)
            except (APITimeoutError, APIError) as exc:
                wait = self.retry_delay * (attempt + 1)
                logger.warning("API error (attempt %d/%d). Waiting %.1fs: %s",
                               attempt + 1, self.max_retries, wait, exc)
                if attempt < self.max_retries - 1:
                    time.sleep(wait)
                else:
                    raise

        raise RuntimeError(f"All {self.max_retries} attempts failed for model {model_id}")
