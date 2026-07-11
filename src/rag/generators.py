"""
Answer generators with a common interface: `.generate(system, user) -> str`.

- CohereGenerator: online, uses Cohere Chat (command-a).
- OllamaGenerator: offline, talks to a local Ollama server (llama3.2 etc.).

The RagAgent takes whichever one it's given, so switching online/offline only
changes which generator is constructed.
"""
from __future__ import annotations

from config import CFG


class CohereGenerator:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        import cohere
        self.client = cohere.ClientV2(api_key=api_key or CFG.cohere_api_key)
        self.model = model or CFG.chat_model

    def generate(self, system: str, user: str) -> str:
        resp = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
        )
        return resp.message.content[0].text


class OllamaGenerator:
    def __init__(self, model: str | None = None, url: str | None = None):
        self.model = model or CFG.ollama_model
        self.url = (url or CFG.ollama_url).rstrip("/")

    def generate(self, system: str, user: str) -> str:
        import requests
        resp = requests.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
