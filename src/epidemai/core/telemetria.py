"""
LOG DE METADADOS DE FORMA (§62.25)
==================================

Uma linha JSONL por request, só com a **forma**: hash salgado da mensagem,
tamanho do histórico, n_hits, chars da resposta e duração por fase. Nunca o
texto da pergunta, da resposta ou do contexto — nem em debug, nem em exceção.

Por que existe: dois dos itens que sobraram da otimização (§62.24) valem
`taxa × ganho`, e a taxa não existe localmente — o access log do uvicorn tinha
10 linhas, todas de teste, sem corpo (§62.15). O log converte "multi-turno" e
"clientes concorrentes" de adjetivo em multiplicador; e a resposta pode ser
"não construa", que também é resultado.

Por que o hash é SALGADO: hash de pergunta de saúde sem sal é reversível por
dicionário — "Qual o prazo de notificação de caso de SRAG?" está a um chute de
distância. O sal vem de `EPIDEMAI_LOG_SAL` ou, se vazio, de um `.sal` ao lado
do log (criado uma vez, modo 0600). O hash vira pseudônimo estável: conta
repetição da mesma pergunta sem guardar a pergunta.

Retenção: um arquivo por dia (`trafego-AAAA-MM-DD.jsonl`). Não há rotação
automática — apagar arquivo velho é decisão do operador (o volume é de bytes
por request).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from collections.abc import Iterator
from typing import Any, get_args

from .contratos import SeloEpistemico

from .config import settings

log = logging.getLogger(__name__)

_lock = threading.Lock()
_sais: dict[str, bytes] = {}


def hash_mensagem(texto: str, sal: bytes) -> str:
    """Pseudônimo estável de 16 hex: mesma pergunta -> mesmo hash; sal
    diferente (outra instalação) -> hash diferente."""
    return hashlib.sha256(sal + texto.encode("utf-8")).hexdigest()[:16]


def _sal_efetivo(base: Path, sal_env: str) -> bytes:
    """Sal da instalação: o da env, ou um `.sal` ao lado do log (gerado uma
    vez). Em memória por diretório para não reler o arquivo a cada request."""
    if sal_env:
        return sal_env.encode("utf-8")
    chave = str(base.parent)
    if chave not in _sais:
        caminho = base.parent / ".sal"
        if caminho.exists():
            dado = caminho.read_text(encoding="utf-8").strip().encode("utf-8")
        else:
            dado = os.urandom(32).hex().encode("utf-8")
            base.parent.mkdir(parents=True, exist_ok=True)
            caminho.write_text(dado.decode("ascii") + "\n", encoding="utf-8")
            os.chmod(caminho, 0o600)
        _sais[chave] = dado
    return _sais[chave]


def _arquivo(base: Path, dia: str) -> Path:
    """`trafego.jsonl` -> `trafego-2026-10-18.jsonl`."""
    return base.with_name(f"{base.stem}-{dia}{base.suffix}")


def registrar(**campos: Any) -> None:
    """Chamada única dos endpoints. Falha de log NUNCA vira erro de resposta:
    o log é acessório, o chat não."""
    try:
        _registrar(settings.log_metadados, settings.log_sal, campos)
    except Exception:  # noqa: BLE001
        log.warning("telemetria: falha ao registrar", exc_info=True)


def _registrar(base: Path | None, sal_env: str, campos: dict[str, Any]) -> None:
    """Separado de `registrar` para o teste poder fixar caminho e sal."""
    if base is None:
        return
    with _lock:
        msg = campos.get("msg")
        # Fail closed: nunca serializar objetos aninhados nem campos novos de
        # texto livre, que podem conter consultas ou respostas do usuário.
        numericos = {"n_hist", "hist_chars", "n_imagens", "n_hits", "chars",
                     "ctx_chars", "total_s", "recuperacao_s", "passos_s",
                     "guard_ok", "concluiu", "primeiro_delta_s",
                     "nlu_latencia_ms", "nlu_confianca", "nlu_aceito", "nlu_n_componentes"}
        categorias = {
            "rota": {"perguntar", "perguntar-stream", "deepsearch", "deepsearch-stream"},
            "selo": set(get_args(SeloEpistemico)) | {"SEM RESPOSTA", "ANALITICO", "ANALÍTICO"},
            "erro": {"analitico", "consultas", "nlu", "pipeline", "LlmIndisponivel",
                     "BuscaIndisponivel", "prazo_excedido", "ocupado"},
            "nlu_decisao": {"executar", "clarificar", "fora_escopo", "nao_respondível",
                            "documental", "multi", "abstencao"},
            "nlu_rota_final": {"RAG", "CONFIRMAR", "CONSULTAR", "CLARIFICAR",
                               "FORA_ESCOPO", "NAO_RESPONDIVEL"},
        }
        campos = {k: v for k, v in campos.items()
                  if (k in numericos and type(v) in (int, float, bool))
                  or (k in categorias and isinstance(v, str) and v in categorias[k])}
        if msg is not None:
            campos = {**campos,
                      "msg": hash_mensagem(msg, _sal_efetivo(base, sal_env))}
        linha = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **campos}
        arquivo = _arquivo(base, time.strftime("%Y-%m-%d"))
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        with arquivo.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(linha, ensure_ascii=False) + "\n")


@contextmanager
def span_otel(nome: str, atributos: dict[str, Any]) -> Iterator[Any]:
    """Envolve a operação; não registra dados textuais nos atributos."""
    permitidos = {"latencia_ms", "hits", "n_hits", "chars", "ctx_chars",
                  "total_s", "recuperacao_s", "status_code", "concluiu", "guard_ok"}
    try:
        from opentelemetry import trace
        contexto = trace.get_tracer("epidemai").start_as_current_span(
            nome, record_exception=False, set_status_on_exception=False
        )
    except Exception:
        contexto = nullcontext(None)
    with contexto as span:
        if span is not None:
            for chave, valor in atributos.items():
                if chave in permitidos and type(valor) in (int, float, bool):
                    span.set_attribute(chave, valor)
        yield span


def registrar_span_otel(nome: str, atributos: dict[str, Any]) -> dict[str, Any]:
    """Emite span OpenTelemetry opcional e sanitizado.

    Campos permitidos: métricas numéricas e contadores de forma.
    Texto clínico bruto ou PII são estritamente descartados.
    """
    chaves_permitidas = {
        "latencia_ms", "hits", "n_hits", "chars", "ctx_chars",
        "total_s", "recuperacao_s", "status_code", "concluiu", "guard_ok"
    }
    sanitizados = {
        k: v for k, v in atributos.items()
        if k in chaves_permitidas and isinstance(v, (int, float, bool))
    }

    try:
        from opentelemetry import trace
        tracer = trace.get_tracer("epidemai")
        with tracer.start_as_current_span(nome) as span:
            for k, v in sanitizados.items():
                span.set_attribute(k, v)
    except (ImportError, Exception):
        pass

    return {
        "nome": nome,
        "atributos": sanitizados,
    }
