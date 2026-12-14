"""Cache exato pós-retrieval com admissão por qualidade e Best-of-2.

A chave usa apenas o payload completo já montado após o retrieval real
(instruções + trechos recuperados `[Fonte N]` + pergunta + parâmetros de
geração), evitando colisão semântica e dados obsoletos após reindexação.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import copy
from dataclasses import dataclass
import hashlib
import json
import re
import threading
import time
from typing import Any

from .guard import REFERENCIA
from .llm_client import MAX_TOKENS_NOMINAL

_RE_ESPACOS = re.compile(r"\s+")
_PONTUACAO_FINAL = (".", "!", "?", ")", "]", '"', "'")
_PONTUACAO_INCOMPLETA = (",", ";", ":", "-", "—", "/")
# ~630 tokens * ~3,5 chars/token (MAX_TOKENS_NOMINAL=700, §62.23)
MAX_CHARS_ADMISSAO_CACHE = int(MAX_TOKENS_NOMINAL * 0.90 * 3.5)


def _cfg_bool(cfg: Any, nome: str, padrao: bool) -> bool:
    val = getattr(cfg, nome, padrao)
    return val if isinstance(val, bool) else padrao


def _cfg_int(cfg: Any, nome: str, padrao: int) -> int:
    val = getattr(cfg, nome, padrao)
    return val if isinstance(val, int) and not isinstance(val, bool) else padrao


def _cfg_float(cfg: Any, nome: str, padrao: float) -> float:
    val = getattr(cfg, nome, padrao)
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else padrao


def _cfg_primitivo(cfg: Any, nome: str) -> Any:
    val = getattr(cfg, nome, None)
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    return None


def requisicao_elegivel_cache(
    cfg: Any,
    historico: list[dict[str, Any]] | None,
    midia: dict[str, Any] | None,
) -> bool:
    """Elegível somente se cache ligado explicitamente, sem histórico e sem imagem."""
    if not _cfg_bool(cfg, "cache_resposta_ativo", False):
        return False
    if _cfg_int(cfg, "cache_resposta_max_itens", 128) <= 0:
        return False
    if historico:
        return False
    return midia is None


def chave_cache_resposta(
    mensagens: list[dict[str, Any]],
    cfg: Any,
    *,
    max_tokens: int = MAX_TOKENS_NOMINAL,
) -> str:
    """Hash SHA-256 determinístico das mensagens completas e parâmetros do LLM."""
    params_llm = {
        "llm_model": _cfg_primitivo(cfg, "llm_model"),
        "llm_temperature": _cfg_primitivo(cfg, "llm_temperature"),
        "llm_top_k": _cfg_primitivo(cfg, "llm_top_k"),
        "llm_top_p": _cfg_primitivo(cfg, "llm_top_p"),
        "llm_repeat_penalty": _cfg_primitivo(cfg, "llm_repeat_penalty"),
        "llm_presence_penalty": _cfg_primitivo(cfg, "llm_presence_penalty"),
        "llm_enable_thinking": _cfg_primitivo(cfg, "llm_enable_thinking"),
        "llm_quote_before_answer": _cfg_primitivo(cfg, "llm_quote_before_answer"),
        "llm_grammar_gbnf": _cfg_primitivo(cfg, "llm_grammar_gbnf"),
        "llm_prompt_conciso": _cfg_primitivo(cfg, "llm_prompt_conciso"),
        "max_tokens": max_tokens,
    }
    blob = json.dumps(
        {"mensagens": mensagens, "params": params_llm},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _tem_repeticao_degenerada(texto: str) -> bool:
    contagem: dict[str, int] = {}
    for linha in texto.splitlines():
        norm = _RE_ESPACOS.sub(" ", linha).strip().lower()
        if len(norm) < 25:
            continue
        contagem[norm] = contagem.get(norm, 0) + 1
        if contagem[norm] >= 3:
            return True
    return False


def avaliar_admissao_cache(
    resposta: str,
    selo: str,
    guard: dict[str, Any],
    *,
    max_chars: int = MAX_CHARS_ADMISSAO_CACHE,
) -> tuple[bool, tuple[int, ...]]:
    """Portão de qualidade: impede congelar recusas, alucinações ou saídas truncadas."""
    if selo != "DOCUMENTAL" or not bool(guard.get("aprovado")):
        return False, (0, 0, 0)
    txt = (resposta or "").strip()
    if not txt or len(txt) > max_chars:
        return False, (0, 0, 0)
    if txt[-1] in _PONTUACAO_INCOMPLETA:
        return False, (0, 0, 0)
    refs = {m.group(0).lower() for m in REFERENCIA.finditer(txt)}
    if _tem_repeticao_degenerada(txt):
        return False, (0, 0, 0)
    terminou_limpo = 1 if txt.endswith(_PONTUACAO_FINAL) else 0
    return True, (1 if refs else 0, terminou_limpo, min(len(refs), 4), -len(txt))


@dataclass
class _EntradaCache:
    payload: dict[str, Any]
    score: tuple[int, ...]
    criado_em: float


class CacheRespostaExacta:
    """LRU thread-safe com TTL, admissão 2-hit/Best-of-2 e bypass auto-corretivo."""

    def __init__(
        self,
        *,
        max_itens: int = 128,
        ttl_s: float = 7200.0,
        dois_hits: bool = True,
        relogio: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_itens = max(0, int(max_itens))
        self._ttl_s = max(0.0, float(ttl_s))
        self._dois_hits = bool(dois_hits)
        self._relogio = relogio
        self._lock = threading.Lock()
        self._promovidos: OrderedDict[str, _EntradaCache] = OrderedDict()
        self._sombras: OrderedDict[str, _EntradaCache] = OrderedDict()

    def _expirado(self, entrada: _EntradaCache, agora: float) -> bool:
        return self._ttl_s > 0.0 and (agora - entrada.criado_em) > self._ttl_s

    def _guardar_lru(
        self,
        mapa: OrderedDict[str, _EntradaCache],
        chave: str,
        entrada: _EntradaCache,
    ) -> None:
        mapa[chave] = entrada
        mapa.move_to_end(chave)
        while len(mapa) > self._max_itens:
            mapa.popitem(last=False)

    def consultar(self, chave: str) -> dict[str, Any] | None:
        if self._max_itens <= 0:
            return None
        agora = self._relogio()
        with self._lock:
            entrada = self._promovidos.get(chave)
            if entrada is None:
                return None
            if self._expirado(entrada, agora):
                del self._promovidos[chave]
                return None
            self._promovidos.move_to_end(chave)
            return copy.deepcopy(entrada.payload)

    def registrar(
        self,
        chave: str,
        payload: dict[str, Any],
        *,
        forcar_promocao: bool = False,
    ) -> str:
        """Avalia e registra `payload` no cache (`promovido`, `sombra` ou `rejeitado`)."""
        if self._max_itens <= 0:
            return "rejeitado"
        admitido, score = avaliar_admissao_cache(
            str(payload.get("resposta", "")),
            str(payload.get("selo", "")),
            payload.get("guard") if isinstance(payload.get("guard"), dict) else {},
        )
        if not admitido:
            return "rejeitado"

        copia = copy.deepcopy(payload)
        agora = self._relogio()
        with self._lock:
            if forcar_promocao or not self._dois_hits:
                self._sombras.pop(chave, None)
                self._guardar_lru(self._promovidos, chave, _EntradaCache(copia, score, agora))
                return "promovido"

            sombra = self._sombras.get(chave)
            if sombra is None or self._expirado(sombra, agora):
                self._guardar_lru(self._sombras, chave, _EntradaCache(copia, score, agora))
                return "sombra"

            melhor = _EntradaCache(copia, score, agora) if score >= sombra.score else _EntradaCache(
                sombra.payload, sombra.score, agora
            )
            del self._sombras[chave]
            self._guardar_lru(self._promovidos, chave, melhor)
            return "promovido"


def criar_cache_resposta_de_cfg(cfg: Any) -> CacheRespostaExacta:
    return CacheRespostaExacta(
        max_itens=_cfg_int(cfg, "cache_resposta_max_itens", 128),
        ttl_s=_cfg_float(cfg, "cache_resposta_ttl_s", 7200.0),
        dois_hits=_cfg_bool(cfg, "cache_resposta_dois_hits", True),
    )
