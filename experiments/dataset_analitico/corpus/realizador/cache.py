"""Cache JSONL versionado, concorrência-seguro e atômico por chave (blueprint, model, prompt_hash)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any
import warnings

try:  # POSIX
    import fcntl
except ImportError:  # pragma: no cover - plataformas sem fcntl
    fcntl = None  # type: ignore[assignment]
try:  # Windows
    import msvcrt
except ImportError:  # pragma: no cover
    msvcrt = None  # type: ignore[assignment]

from ..planejador_blueprints import BlueprintExemploV7
from .prompts import (
    CONFIG_VALIDACAO_PADRAO,
    DEFAULT_MODEL_ID,
    ConfigValidacaoRealizacao,
    calcular_prompt_hash_instrucoes,
)
from .validacao import _processar_item_unico


# --------------------------------------------------------------------------------------
# Cache JSONL (concorrência-seguro e multi-modelo)
# --------------------------------------------------------------------------------------

_CacheChave = tuple[str, str, str]
_ERRNOS_LOCK_CONTENCAO: frozenset[int] = frozenset(
    e for e in (errno.EACCES, errno.EAGAIN, getattr(errno, "EWOULDBLOCK", errno.EAGAIN), getattr(errno, "EDEADLK", errno.EAGAIN))
)


@dataclass(frozen=True)
class ResultadoSalvamento:
    gravados: int
    ignorados: tuple[str, ...]
    linhas_corrompidas: int
    total_no_arquivo: int


def _chave_cache_registro(obj: dict[str, Any]) -> _CacheChave:
    return (str(obj.get("blueprint_id", "")), str(obj.get("model_id", "")), str(obj.get("prompt_hash", "")))


def _tentar_travar_fd(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif msvcrt is not None:  # pragma: no cover
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)


def _destravar_fd(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
    elif msvcrt is not None:  # pragma: no cover
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


@contextmanager
def _lock_exclusivo(caminho_lock: Path, timeout_s: float) -> Iterator[None]:
    """Lock exclusivo entre processos e threads via arquivo sidecar."""
    caminho_lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(caminho_lock), os.O_RDWR | os.O_CREAT, 0o644)
    travado = False
    try:
        if fcntl is None and msvcrt is None:  # pragma: no cover
            warnings.warn("sem suporte a lock de arquivo nesta plataforma; escrita concorrente não é segura", stacklevel=3)
        else:
            inicio = time.monotonic()
            while True:
                try:
                    _tentar_travar_fd(fd)
                    travado = True
                    break
                except OSError as exc:
                    if exc.errno not in _ERRNOS_LOCK_CONTENCAO:
                        raise
                    if time.monotonic() - inicio > timeout_s:
                        raise TimeoutError(f"timeout ao obter lock {caminho_lock}") from exc
                    time.sleep(0.05)
        yield
    finally:
        try:
            if travado:
                _destravar_fd(fd)
        finally:
            os.close(fd)


def _ler_jsonl_tolerante(caminho: Path) -> tuple[dict[_CacheChave, dict[str, Any]], int]:
    """Lê JSONL ignorando linhas corrompidas; deduplica por ``(blueprint_id, model_id, prompt_hash)``."""
    registros: dict[_CacheChave, dict[str, Any]] = {}
    corrompidas = 0
    if not caminho.is_file():
        return registros, corrompidas
    with caminho.open("r", encoding="utf-8", errors="replace") as fh:
        for linha in fh:
            if not linha.strip():
                continue
            try:
                obj = json.loads(linha)
            except json.JSONDecodeError:
                corrompidas += 1
                continue
            if not isinstance(obj, dict) or not obj.get("blueprint_id"):
                corrompidas += 1
                continue
            registros[_chave_cache_registro(obj)] = obj
    return registros, corrompidas


def _gravar_jsonl_atomico(caminho: Path, registros: dict[_CacheChave, dict[str, Any]]) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=str(caminho.parent), prefix=f"{caminho.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for chave in sorted(registros):
                fh.write(json.dumps(registros[chave], ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, caminho)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _preparar_registros_salvamento(
    registros: list[dict[str, Any]],
    *,
    model_id: str | None,
    prompt_hash: str | None,
) -> tuple[dict[_CacheChave, dict[str, Any]], list[str]]:
    p_hash = prompt_hash or calcular_prompt_hash_instrucoes()
    m_id = model_id or DEFAULT_MODEL_ID
    preparados: dict[_CacheChave, dict[str, Any]] = {}
    ignorados: list[str] = []
    for reg in registros:
        item = dict(reg)
        item["prompt_hash"] = (prompt_hash if prompt_hash is not None else item.get("prompt_hash")) or p_hash
        item["model_id"] = (model_id if model_id is not None else item.get("model_id")) or m_id
        bid = str(item.get("blueprint_id", ""))
        if not bid or not item.get("spec_hash"):
            ignorados.append(bid or "<sem_blueprint_id>")
            continue
        preparados[_chave_cache_registro(item)] = item
    return preparados, ignorados


def salvar_cache_realizacoes_jsonl(
    caminho: Path,
    registros: list[dict[str, Any]] | dict[str, dict[str, Any]],
    *,
    model_id: str | None = None,
    prompt_hash: str | None = None,
    estrito: bool = True,
    timeout_lock_s: float = 120.0,
) -> ResultadoSalvamento:
    """Persiste aprovações (ler→mesclar→gravar) sob lock exclusivo, com temporário único e ``os.replace``."""
    registros = list(registros.values()) if isinstance(registros, dict) else list(registros)
    preparados, ignorados = _preparar_registros_salvamento(
        registros, model_id=model_id, prompt_hash=prompt_hash,
    )
    if ignorados:
        if estrito:
            raise ValueError(f"registros sem blueprint_id/spec_hash: {ignorados[:10]}")
        warnings.warn(f"{len(ignorados)} registro(s) ignorado(s) por falta de blueprint_id/spec_hash", stacklevel=2)

    caminho.parent.mkdir(parents=True, exist_ok=True)
    with _lock_exclusivo(caminho.with_name(f"{caminho.name}.lock"), timeout_lock_s):
        existentes, corrompidas = _ler_jsonl_tolerante(caminho)
        if corrompidas:
            warnings.warn(f"{corrompidas} linha(s) corrompida(s) descartada(s) ao regravar {caminho}", stacklevel=2)
        existentes.update(preparados)
        _gravar_jsonl_atomico(caminho, existentes)
    return ResultadoSalvamento(
        gravados=len(preparados),
        ignorados=tuple(ignorados),
        linhas_corrompidas=corrompidas,
        total_no_arquivo=len(existentes),
    )


def _reconstruir_pergunta_marcada(anot: Any) -> str:
    if not isinstance(anot, dict):
        return ""
    entrada = anot.get("entrada")
    comps_raw = anot.get("componentes")
    if not isinstance(entrada, dict) or not isinstance(comps_raw, list):
        return ""
    perg = entrada.get("pergunta")
    if not isinstance(perg, str):
        return ""
    comps_validos: list[dict[str, Any]] = []
    for c in comps_raw:
        if not isinstance(c, dict):
            return ""
        cid = c.get("id")
        tr = c.get("trecho")
        if not isinstance(cid, str) or not cid or not isinstance(tr, dict):
            return ""
        if tr.get("fonte") != "pergunta":
            continue
        ini = tr.get("inicio")
        fim = tr.get("fim")
        if (
            not isinstance(ini, int)
            or isinstance(ini, bool)
            or not isinstance(fim, int)
            or isinstance(fim, bool)
            or not isinstance(tr.get("texto"), str)
        ):
            return ""
        comps_validos.append(c)
    comps_validos.sort(key=lambda c: int(c["trecho"]["inicio"]), reverse=True)
    pm = perg
    ultimo_inicio = len(perg)
    for c in comps_validos:
        ini = int(c["trecho"]["inicio"])
        fim = int(c["trecho"]["fim"])
        if ini < 0 or fim < ini or fim > ultimo_inicio:
            return ""
        pm = pm[:ini] + f"[[{c['id']}|{c['trecho']['texto']}]]" + pm[fim:]
        ultimo_inicio = ini
    return pm


def _resposta_a_partir_de_registro(obj: dict[str, Any]) -> dict[str, Any]:
    """Reconstitui resposta do LLM preservando ``esclarecimento`` e spans válidos."""
    resp = dict(obj)
    anot_raw = resp.get("anotacao")
    anot = anot_raw if isinstance(anot_raw, dict) else {}
    entrada_raw = anot.get("entrada")
    entrada = entrada_raw if isinstance(entrada_raw, dict) else {}
    if "pergunta_marcada" not in resp:
        resp["pergunta_marcada"] = _reconstruir_pergunta_marcada(anot)
    if "historico" not in resp:
        hist = entrada.get("historico", [])
        resp["historico"] = hist if isinstance(hist, list) else []
    if "esclarecimento" not in resp and anot.get("esclarecimento") is not None:
        resp["esclarecimento"] = anot["esclarecimento"]
    resp.setdefault("evidencias_citadas", [])
    return resp


def _descartar_pares_incompletos_cache(
    validos: dict[str, dict[str, Any]],
    mapa_blueprints: dict[str, BlueprintExemploV7],
) -> int:
    esperados = Counter(bp.par_minimo_id for bp in mapa_blueprints.values() if bp.par_minimo_id is not None)
    contagem = Counter(r["par_minimo_id"] for r in validos.values() if r["par_minimo_id"] is not None)
    removidos = 0
    for bid in list(validos):
        pid = validos[bid]["par_minimo_id"]
        if pid is not None and contagem[pid] < max(2, esperados[pid]):
            del validos[bid]
            removidos += 1
    return removidos


def _checar_chaves_cache_entrada(
    obj: dict[str, Any],
    bp: BlueprintExemploV7,
    hashes_aceitos: Collection[str],
    m_id: str,
) -> str | None:
    if obj.get("spec_hash") != bp.spec_hash():
        return "spec_divergente"
    if obj.get("prompt_hash") not in hashes_aceitos:
        return "prompt_divergente"
    if obj.get("model_id") != m_id:
        return "modelo_divergente"
    return None


def carregar_cache_realizacoes_com_diagnostico(
    caminho: Path,
    *,
    mapa_blueprints: dict[str, BlueprintExemploV7],
    model_id: str | None = None,
    prompt_hash: str | None = None,
    prompt_hashes_aceitos: Collection[str] | None = None,
    config: ConfigValidacaoRealizacao = CONFIG_VALIDACAO_PADRAO,
    timeout_lock_s: float = 120.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Carrega do cache só realizações com chave estendida coincidente, revalidadas em CPU e com pares completos."""
    diag: dict[str, Any] = {
        "linhas_corrompidas": 0,
        "bp_desconhecido": 0,
        "spec_divergente": 0,
        "prompt_divergente": 0,
        "modelo_divergente": 0,
        "revalidacao_falhou": {},
        "par_incompleto": 0,
        "validos": 0,
    }
    if not caminho.is_file():
        return {}, diag
    p_hash = prompt_hash or calcular_prompt_hash_instrucoes()
    hashes_ordenados = list(dict.fromkeys(prompt_hashes_aceitos)) if prompt_hashes_aceitos is not None else [p_hash]
    if not hashes_ordenados:
        hashes_ordenados = [p_hash]
    hashes_set = set(hashes_ordenados)
    prioridade_hash = {h: i for i, h in enumerate(hashes_ordenados)}
    m_id = model_id or DEFAULT_MODEL_ID

    with _lock_exclusivo(caminho.with_name(f"{caminho.name}.lock"), timeout_lock_s):
        registros, diag["linhas_corrompidas"] = _ler_jsonl_tolerante(caminho)

    ordenadas = sorted(
        registros.values(),
        key=lambda o: (
            prioridade_hash.get(str(o.get("prompt_hash", "")), len(hashes_ordenados)),
            0 if o.get("model_id") == m_id else 1,
            str(o.get("blueprint_id", "")),
            str(o.get("model_id", "")),
        ),
    )
    falhas: Counter[str] = Counter()
    validos: dict[str, dict[str, Any]] = {}
    for obj in ordenadas:
        bid = str(obj.get("blueprint_id", ""))
        if bid in validos:
            continue
        bp = mapa_blueprints.get(bid)
        if bp is None:
            diag["bp_desconhecido"] += 1
            continue
        erro_chave = _checar_chaves_cache_entrada(obj, bp, hashes_set, m_id)
        if erro_chave is not None:
            diag[erro_chave] += 1
            continue
        reg, motivo = _processar_item_unico(
            _resposta_a_partir_de_registro(obj),
            bp,
            config=config,
            model_id=str(obj["model_id"]),
            prompt_hash=str(obj["prompt_hash"]),
        )
        if reg is None:
            falhas[motivo or "ERRO"] += 1
            continue
        reg["spec_hash"] = obj["spec_hash"]
        validos[bid] = reg
    diag["revalidacao_falhou"] = dict(falhas)
    diag["par_incompleto"] = _descartar_pares_incompletos_cache(validos, mapa_blueprints)
    diag["validos"] = len(validos)
    return validos, diag


def carregar_cache_realizacoes_jsonl(
    caminho: Path,
    *,
    mapa_blueprints: dict[str, BlueprintExemploV7],
    model_id: str | None = None,
    prompt_hash: str | None = None,
    prompt_hashes_aceitos: Collection[str] | None = None,
    config: ConfigValidacaoRealizacao = CONFIG_VALIDACAO_PADRAO,
    timeout_lock_s: float = 120.0,
) -> dict[str, dict[str, Any]]:
    """Versão sem diagnóstico de ``carregar_cache_realizacoes_com_diagnostico``."""
    validos, _diag = carregar_cache_realizacoes_com_diagnostico(
        caminho,
        mapa_blueprints=mapa_blueprints,
        model_id=model_id,
        prompt_hash=prompt_hash,
        prompt_hashes_aceitos=prompt_hashes_aceitos,
        config=config,
        timeout_lock_s=timeout_lock_s,
    )
    return validos
