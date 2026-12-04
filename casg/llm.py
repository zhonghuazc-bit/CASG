"""LLM 客户端抽象。

SDK 不绑定任何厂商：只要提供 OpenAI 兼容的 ``/chat/completions`` 端点即可接入
（DeepSeek、OpenAI、vLLM、Ollama 等）。测试或离线场景可注入 :class:`MockLLMClient`。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Protocol

from .schema import LLMError


class LLMClient(Protocol):
    """最小 LLM 接口：给定 system / user 消息，返回纯文本响应。"""

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - 协议定义
        ...


@dataclass
class OpenAIChatClient:
    """OpenAI 兼容聊天客户端。

    Parameters
    ----------
    model : str
        模型名，例如 ``"deepseek-v4-flash"``。
    api_key : str, optional
        未提供时读取环境变量 ``CASG_API_KEY`` / ``OPENAI_API_KEY``。
    base_url : str
        兼容端点根地址，默认 DeepSeek。
    temperature, max_tokens, timeout, max_retries
        调用参数与重试策略。
    """

    model: str = "deepseek-v4-flash"
    api_key: Optional[str] = None
    base_url: str = "https://api.deepseek.com/v1"
    temperature: float = 0.15
    max_tokens: int = 4096
    timeout: float = 120.0
    max_retries: int = 3
    retry_backoff: float = 1.5
    _client: object = field(default=None, init=False, repr=False)

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        key = self.api_key or os.getenv("CASG_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            raise LLMError("未提供 API key（参数 api_key 或环境变量 CASG_API_KEY）")
        try:
            from openai import OpenAI  # 延迟导入，核心逻辑无需该依赖
        except ImportError as exc:  # pragma: no cover
            raise LLMError("使用在线 LLM 需安装依赖：pip install 'casg-grading[llm]'") from exc
        self._client = OpenAI(api_key=key, base_url=self.base_url, timeout=self.timeout)
        return self._client

    def complete(self, system: str, user: str) -> str:
        client = self._ensure_client()
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001 - 统一包装为 LLMError
                last_err = exc
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_backoff ** attempt)
        raise LLMError(f"LLM 调用失败（已重试 {self.max_retries} 次）: {last_err}")


@dataclass
class MockLLMClient:
    """确定性 LLM，用于单元测试与离线演示。

    Parameters
    ----------
    responder : callable, optional
        接收 ``(system, user)`` 返回文本；未提供时使用 ``response``。
    response : str
        固定响应文本。
    responses : list, optional
        依次弹出的响应队列，耗尽后回退到 ``response`` / ``responder``。
    """

    responder: Optional[Callable[[str, str], str]] = None
    response: str = ""
    responses: List[str] = field(default_factory=list)
    calls: List[dict] = field(default_factory=list, init=False, repr=False)

    def complete(self, system: str, user: str) -> str:
        self.calls.append({"system": system, "user": user})
        if self.responses:
            return self.responses.pop(0)
        if self.responder is not None:
            return self.responder(system, user)
        return self.response


def extract_json(text: str) -> dict:
    """从模型输出中稳健地抽取第一个 JSON 对象。

    依次尝试：直接解析、```json 代码块、``` 代码块、首个 ``{`` 到末个 ``}``。
    """
    if not text or not isinstance(text, str):
        raise LLMError("LLM 响应为空")
    cleaned = "\n".join(
        line for line in text.splitlines() if not line.strip().startswith("```")
    )
    for candidate in (text, cleaned):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    import re

    for pattern in (r"```json\s*(.*?)\s*```", r"```\s*(.*?)\s*```", r"(\{.*\})"):
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                continue

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"无法从响应中解析 JSON: {exc}") from exc
    raise LLMError("响应中未找到 JSON 对象")
