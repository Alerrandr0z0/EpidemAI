"""
CLIENTE DO LLM
==============
Fala HTTP com o LiteRT-LM (gemma-4-E2B) em :8081. Antes este código vivia
no SRAGBack; ele se mudou para cá porque quem monta o prompt é quem sabe
o que foi recuperado. O LLM é uma dependência do serviço, como um banco:
o EpidemAI não o sobe, só o chama.

O timeout default é generoso (600 s) porque a geração em CPU é lenta: medido
24-28 tok/s, e uma resposta de 900 tokens leva ~35 s.
"""
from __future__ import annotations

import logging

import httpx

from .config import Settings, settings

log = logging.getLogger(__name__)


class LlmIndisponivel(RuntimeError):
    """O LiteRT-LM não respondeu a tempo ou não está no ar."""


class LlmClient:
    def __init__(self, cfg: Settings | None = None):
        self.cfg = cfg or settings
        self.modelo = self.cfg.llm_model

    def disponivel(self, timeout: float = 5.0) -> bool:
        """Probe barato para o /status. Não carrega modelo nem infere."""
        try:
            r = httpx.get(f"{self.cfg.llm_url}/models", timeout=timeout)
            return r.status_code == 200
        except Exception:  # noqa: BLE001 - probe nunca deve derrubar o status
            return False

    def chat(self, mensagens: list[dict], max_tokens: int = 900) -> str:
        r = httpx.post(
            f"{self.cfg.llm_url}/chat/completions",
            json={
                "model": self.modelo,
                "messages": mensagens,
                "max_tokens": max_tokens,
                "temperature": 0.1,
                "stream": False,
            },
            timeout=self.cfg.llm_timeout,
        )
        if r.status_code != 200:
            raise LlmIndisponivel(f"LLM devolveu {r.status_code}: {r.text[:200]}")
        try:
            return r.json()["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, ValueError) as e:
            raise LlmIndisponivel(f"resposta do LLM sem formato: {e}") from e


def montar_mensagens(pergunta: str, contexto: str, historico,
                     instrucoes: str, n_historico: int = 6) -> list[dict]:
    """Instruções + histórico recente + a pergunta com o contexto.

    O histórico é cortado em `n_historico` porque o contexto recuperado já
    ocupa ~6000 caracteres e o LiteRT-LM foi medido degradando acima de
    ~6k tokens de janela.
    """
    msgs: list[dict] = [{"role": "system", "content": instrucoes}]
    for m in (historico or [])[-n_historico:]:
        msgs.append({"role": m["role"], "content": m["content"]})
    conteudo = (
        f"Contexto:\n{contexto}\n\nPergunta: {pergunta}"
        if contexto
        else f"Pergunta: {pergunta}"
    )
    msgs.append({"role": "user", "content": conteudo})
    return msgs