"""Auditoria de vazamento, Wilson 95% IC, Shortcut Probe e descontaminação cega (ADR-007)."""

from __future__ import annotations

import gc
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU

from .particoes import DECISOES_K5, PAPEIS_V7, _tem_preambulo
from .desenho import calcular_cramers_v

_EMBEDDER_CACHE: dict[str, Any] = {}

_RE_ANO = re.compile(r"\b(?:19|20)\d{2}\b")
_RE_DATA_SE = re.compile(r"\b(?:SE\s*\d{1,2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?)\b", flags=re.IGNORECASE)
_RE_UF = re.compile(
    r"\b(?:AC|AL|AP|AM|BA|CE|DF|ES|GO|MA|MT|MS|MG|PA|PB|PR|PE|PI|RJ|RN|RS|RO|RR|SC|SP|SE|TO)\b",
)
_RE_LOC_EXTENSO = re.compile(
    r"\b(?:Brasil|Norte|Nordeste|Centro-Oeste|Sudeste|Sul|"
    r"São Paulo|Rio de Janeiro|Minas Gerais|Bahia|Paraná|Rio Grande do Sul|Pernambuco|Ceará)\b",
    flags=re.IGNORECASE,
)
_RE_FAIXA = re.compile(
    r"\b(?:\d+\s*(?:a|-)\s*\d+\s*anos?|menores?\s+de\s+\d+\s*anos?|idosos?|crianças?|gestantes?)\b",
    flags=re.IGNORECASE,
)
_RE_AGRAVO = re.compile(
    r"\b(?:SRAG|COVID-?19|influenza|dengue|chikungunya|zika|malária|tuberculose|"
    r"meningite|sarampo|poliomielite|VSR|bronquiolite)\b",
    flags=re.IGNORECASE,
)
_RE_METRICA = re.compile(
    r"\b(?:taxa\s+de\s+\w+|letalidade|mortalidade|incidência|prevalência|"
    r"excesso\s+de\s+óbitos?|óbitos?|hospitalizações?|internações?|casos?|notificações?)\b",
    flags=re.IGNORECASE,
)
_RE_NUM = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_RE_ESPACOS = re.compile(r"\s+")
_RE_CONECTIVOS = re.compile(r"\b(?:e|ou|além de|em seguida|depois|também|enquanto|mas|porém)\b", flags=re.IGNORECASE)


def calcular_ic_wilson_95(
    sucessos: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Calcula intervalo de confiança de Wilson (95% padrão) para proporção binomial."""
    if total <= 0:
        raise ValueError("total deve ser >= 1 para cálculo do IC de Wilson")
    if sucessos < 0 or sucessos > total:
        raise ValueError(f"sucessos={sucessos} fora do intervalo [0, {total}]")
    n = float(total)
    p = float(sucessos) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centro = (p + z2 / (2.0 * n)) / denom
    margem = (z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    return max(0.0, centro - margem), min(1.0, centro + margem)


def mascarar_esqueleto_sintatico(texto: str) -> str:
    """Substitui entidades epidemiológicas e números por marcadores canônicos para contagem de esqueletos."""
    norm = unicodedata.normalize("NFC", texto)
    norm = _RE_DATA_SE.sub("<DATA>", norm)
    norm = _RE_ANO.sub("<ANO>", norm)
    norm = _RE_FAIXA.sub("<FAIXA>", norm)
    norm = _RE_UF.sub("<LOC>", norm)
    norm = _RE_LOC_EXTENSO.sub("<LOC>", norm)
    norm = _RE_AGRAVO.sub("<AGRAVO>", norm)
    norm = _RE_METRICA.sub("<METRICA>", norm)
    norm = _RE_NUM.sub("<NUM>", norm)
    return _RE_ESPACOS.sub(" ", norm).strip().casefold()


def _componentes_ordenados(anotacao: AnotacaoNLU) -> list[Any]:
    return sorted(
        anotacao.componentes,
        key=lambda c: (0 if c.trecho.fonte == "pergunta" else 1, c.trecho.inicio, c.trecho.fim),
    )


def _extrair_features_superficie(anotacao: AnotacaoNLU) -> list[float]:
    perg = unicodedata.normalize("NFC", anotacao.entrada.pergunta)
    palavras = perg.split()
    return [
        float(len(perg)),
        float(len(palavras)),
        float(sum(len(w) for w in palavras) / max(1, len(palavras))),
        float(perg.count("?")),
        float(perg.count(",")),
        float(perg.count(";")),
        float(perg.count(":")),
        float(len(_RE_CONECTIVOS.findall(perg))),
        float(1 if _tem_preambulo(anotacao) else 0),
        float(len(anotacao.entrada.historico)),
    ]


def _avaliar_probe_cv(
    x_data: Any,
    y: np.ndarray,
    grupos: np.ndarray,
    *,
    usar_tfidf: bool,
) -> float:
    classes, contagens = np.unique(y, return_counts=True)
    n_grupos_distintos = len(np.unique(grupos))
    if len(classes) < 2 or n_grupos_distintos < 2:
        raise ValueError("Shortcut Probe requer ao menos 2 classes e 2 familia_id distintas")
    n_splits = min(5, int(contagens.min()), n_grupos_distintos)
    if n_splits < 2:
        raise ValueError("amostra insuficiente para validação cruzada agrupada")

    cv = StratifiedGroupKFold(n_splits=n_splits)
    acertos = 0
    total = 0
    for tr_idx, te_idx in cv.split(np.zeros(len(y)), y, grupos):
        if len(np.unique(y[tr_idx])) < 2:
            continue
        x_tr = [x_data[i] for i in tr_idx] if usar_tfidf else np.asarray(x_data)[tr_idx]
        x_te = [x_data[i] for i in te_idx] if usar_tfidf else np.asarray(x_data)[te_idx]
        modelo = (
            make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1), LogisticRegression(max_iter=1000, random_state=42))
            if usar_tfidf
            else make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
        )
        modelo.fit(x_tr, y[tr_idx])
        pred = modelo.predict(x_te)
        acertos += int(np.sum(pred == y[te_idx]))
        total += len(te_idx)
    return (acertos / total) if total > 0 else 0.0


def _calcular_cramers_origem(
    amostra: list[AnotacaoNLU],
    y_dec: list[str],
    proveniencias: dict[str, dict] | None,
) -> float:
    por_id = proveniencias or {}
    cont: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for anot, dec in zip(amostra, y_dec, strict=True):
        prov = por_id.get(anot.id)
        if not isinstance(prov, dict):
            raise ValueError(f"proveniência ausente ou inválida para {anot.id}")
        orig = prov.get("origem_dado", prov.get("origem"))
        if not isinstance(orig, str) or orig.strip().casefold() in {"", "desconhecida"}:
            raise ValueError(f"origem ausente ou inválida na proveniência de {anot.id}")
        cont[orig][dec] += 1
    matriz = np.asarray([[counts.get(d, 0) for d in DECISOES_K5] for counts in cont.values()], dtype=float)
    return calcular_cramers_v(matriz)


def _avaliar_hipotese_ultimo_comp(
    amostra: list[AnotacaoNLU],
    ordenados: list[list[Any]],
) -> tuple[float, int]:
    pares_multi = [(a, comps) for a, comps in zip(amostra, ordenados, strict=True) if len(comps) >= 2]
    if len(pares_multi) < 4:
        return 0.0, len(pares_multi)
    y_m = np.asarray([cs[0].decisao for _, cs in pares_multi])
    grupos_m = np.asarray([a.familia_id for a, _ in pares_multi])
    classes, contagens = np.unique(y_m, return_counts=True)
    if len(classes) < 2 or int(contagens.min()) < 2 or len(np.unique(grupos_m)) < 2:
        return 0.0, len(pares_multi)
    textos_m = [cs[-1].trecho.texto for _, cs in pares_multi]
    return _avaliar_probe_cv(textos_m, y_m, grupos_m, usar_tfidf=True), len(pares_multi)


def executar_shortcut_probe(
    anotacoes: list[AnotacaoNLU],
    *,
    proveniencias: dict[str, dict] | None = None,
    decisao_chance: float = 0.2,
    margem: float = 0.08,
    cramers_v_max: float = 0.15,
    incluir_origem: bool = False,
) -> dict[str, Any]:
    """Executa Shortcut Probe agrupado por ``familia_id``.

    Com ``incluir_origem``, exige origem válida por ID de anotação e lança
    ``ValueError`` se a proveniência de algum item da amostra não a informar.
    """
    amostra = [a for a in anotacoes if a.componentes and a.esclarecimento is None]
    if not amostra:
        raise ValueError("Shortcut Probe exige itens representáveis com componentes")

    ordenados = [_componentes_ordenados(a) for a in amostra]
    y_dec = [comps[0].decisao for comps in ordenados]
    cramers_origem = _calcular_cramers_origem(amostra, y_dec, proveniencias) if incluir_origem else 0.0
    y = np.asarray(y_dec)
    grupos = np.asarray([a.familia_id for a in amostra])

    x_sup = np.asarray([_extrair_features_superficie(a) for a in amostra], dtype=float)
    acuracia_superficie = _avaliar_probe_cv(x_sup, y, grupos, usar_tfidf=False)
    acuracia_ultimo_comp, n_multi = _avaliar_hipotese_ultimo_comp(amostra, ordenados)
    teto = decisao_chance + margem

    violacoes: list[str] = []
    if acuracia_superficie > teto:
        violacoes.append(f"superficie={acuracia_superficie:.4f} > {teto:.4f}")
    if acuracia_ultimo_comp > teto:
        violacoes.append(f"ultimo_componente={acuracia_ultimo_comp:.4f} > {teto:.4f}")
    if incluir_origem and cramers_origem > cramers_v_max:
        violacoes.append(f"cramers_v_origem={cramers_origem:.4f} > {cramers_v_max:.4f}")

    return {
        "n_itens": len(amostra),
        "n_itens_multi_ultimo_comp": n_multi,
        "n_familias": len(set(grupos)),
        "teto_acuracia": teto,
        "cramers_v_max": cramers_v_max,
        "acuracia_superficie": acuracia_superficie,
        "acuracia_hipotese_ultimo_comp": acuracia_ultimo_comp,
        "cramers_v_origem": cramers_origem,
        "violacoes": violacoes,
        "aprovado": not violacoes,
    }


def _carregar_embedder_local(
    modelo_id: str = "hotchpotch/bekko-embedding-v1-a25m",
    *,
    max_seq_length: int = 384,
) -> Callable[[list[str]], np.ndarray]:
    if modelo_id not in _EMBEDDER_CACHE:
        from sentence_transformers import SentenceTransformer

        modelo = SentenceTransformer(modelo_id, local_files_only=True, device="cpu")
        modelo.max_seq_length = max_seq_length
        _EMBEDDER_CACHE[modelo_id] = modelo
    st_model = _EMBEDDER_CACHE[modelo_id]

    def _encode(textos: list[str]) -> np.ndarray:
        if not textos:
            return np.zeros((0, 384), dtype=float)
        vecs = st_model.encode(
            textos,
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=float)

    return _encode


def liberar_cache_embedder() -> None:
    """Descarrega embedders em cache para preservar o orçamento de 8 GB de RAM."""
    _EMBEDDER_CACHE.clear()
    gc.collect()


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    normas = np.linalg.norm(mat, axis=1, keepdims=True)
    normas = np.where(normas == 0.0, 1.0, normas)
    return mat / normas


def _detectar_violacoes_esqueleto(
    lote: list[AnotacaoNLU],
    teto_esqueleto_k: int,
) -> set[str]:
    por_esqueleto: dict[str, list[str]] = defaultdict(list)
    for a in lote:
        por_esqueleto[mascarar_esqueleto_sintatico(a.entrada.pergunta)].append(a.id)
    excedentes: set[str] = set()
    for ids in por_esqueleto.values():
        if len(ids) > teto_esqueleto_k:
            excedentes.update(ids[teto_esqueleto_k:])
    return excedentes


def _detectar_vazamentos_cosseno(
    vecs_a: np.ndarray,
    vecs_b: np.ndarray,
    ids_a: list[str],
    ids_b: list[str],
    limiar_cosseno: float,
    *,
    cego_a: bool,
) -> tuple[set[str], list[dict[str, Any]]]:
    if vecs_a.size == 0 or vecs_b.size == 0:
        return set(), []
    sim = vecs_a @ vecs_b.T
    idx_a, idx_b = np.where(sim >= limiar_cosseno)
    remover_b: set[str] = set()
    detalhes: list[dict[str, Any]] = []
    for i, j in zip(idx_a.tolist(), idx_b.tolist(), strict=True):
        remover_b.add(ids_b[j])
        if not cego_a:
            detalhes.append({"id_ref": ids_a[i], "id_removido": ids_b[j], "cosseno": float(sim[i, j])})
    return remover_b, detalhes


def _passo_descontaminacao(
    corrente: dict[str, list[AnotacaoNLU]],
    *,
    limiar_cosseno: float,
    teto_esqueleto_k: int,
    encode: Callable[[list[str]], np.ndarray],
) -> tuple[dict[str, list[AnotacaoNLU]], dict[str, int], list[dict[str, Any]]]:
    precedencia = ("holdout_externo", "dev_calibracao", "dev_interno", "treino")
    vecs = {p: _l2_normalize(encode([unicodedata.normalize("NFC", a.entrada.pergunta) for a in corrente[p]])) for p in precedencia}
    remover_por_papel: dict[str, set[str]] = {p: set() for p in precedencia}
    detalhes_abertos: list[dict[str, Any]] = []
    contagem_holdout_cega = 0

    for idx_hi, papel_hi in enumerate(precedencia):
        ids_hi = [a.id for a in corrente[papel_hi]]
        for papel_lo in precedencia[idx_hi + 1 :]:
            ids_lo = [a.id for a in corrente[papel_lo]]
            rem_lo, det = _detectar_vazamentos_cosseno(
                vecs[papel_hi], vecs[papel_lo], ids_hi, ids_lo, limiar_cosseno, cego_a=(papel_hi == "holdout_externo"),
            )
            remover_por_papel[papel_lo].update(rem_lo)
            if papel_hi == "holdout_externo":
                contagem_holdout_cega += len(rem_lo)
            else:
                detalhes_abertos.extend({"particao_ref": papel_hi, "particao_lo": papel_lo, **d} for d in det)

    esqueletos_excedentes = {
        p: (_detectar_violacoes_esqueleto(corrente[p], teto_esqueleto_k) if p != "holdout_externo" else set())
        for p in precedencia
    }
    cont_esqueleto_holdout = len(_detectar_violacoes_esqueleto(corrente["holdout_externo"], teto_esqueleto_k))

    for p in precedencia:
        remover_por_papel[p].update(esqueletos_excedentes[p])

    filtradas = {p: [a for a in corrente[p] if a.id not in remover_por_papel[p]] for p in precedencia}
    contagens = {
        "vazamentos_holdout_externo_cego": contagem_holdout_cega,
        "esqueletos_holdout_externo_cego": cont_esqueleto_holdout,
        "removidos_por_papel": {p: len(remover_por_papel[p]) for p in precedencia},
    }
    return filtradas, contagens, detalhes_abertos


def descontaminar_particoes_v7(
    anotacoes_por_papel: dict[str, list[AnotacaoNLU]],
    *,
    reserva_por_papel: dict[str, list[AnotacaoNLU]] | None = None,
    limiar_cosseno: float = 0.86,
    teto_esqueleto_k: int = 20,
    max_passagens: int = 2,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Descontamina partições com proteção cega de ``holdout_externo`` e reposição limitada por reserva."""
    if set(anotacoes_por_papel) != set(PAPEIS_V7):
        raise ValueError(f"partições exigidas são {PAPEIS_V7}")
    if max_passagens < 1:
        raise ValueError("max_passagens deve ser >= 1")

    encode = embed_fn or _carregar_embedder_local()
    corrente = {p: list(anotacoes_por_papel[p]) for p in PAPEIS_V7}
    reservas = {p: list((reserva_por_papel or {}).get(p, [])) for p in PAPEIS_V7}
    alvos = {p: len(anotacoes_por_papel[p]) for p in PAPEIS_V7}
    historico_passagens: list[dict[str, Any]] = []

    for passagem in range(1, max_passagens + 1):
        filtradas, contagens, detalhes_abertos = _passo_descontaminacao(
            corrente, limiar_cosseno=limiar_cosseno, teto_esqueleto_k=teto_esqueleto_k, encode=encode,
        )
        total_removidos = sum(contagens["removidos_por_papel"].values())
        repostos: dict[str, int] = {}
        deficit: dict[str, int] = {}
        for p in PAPEIS_V7:
            faltam = alvos[p] - len(filtradas[p])
            pegos = reservas[p][:faltam]
            reservas[p] = reservas[p][faltam:]
            filtradas[p].extend(pegos)
            repostos[p] = len(pegos)
            deficit[p] = max(0, faltam - len(pegos))

        historico_passagens.append(
            {
                "passagem": passagem,
                **contagens,
                "repostos_por_papel": repostos,
                "deficit_por_papel": deficit,
                "detalhes_nao_holdout": detalhes_abertos,
            },
        )
        corrente = filtradas
        if total_removidos == 0:
            break

    final_chk = _passo_descontaminacao(
        corrente, limiar_cosseno=limiar_cosseno, teto_esqueleto_k=teto_esqueleto_k, encode=encode,
    )
    if embed_fn is None:
        liberar_cache_embedder()
    pendencias_finais = sum(final_chk[1]["removidos_por_papel"].values()) + final_chk[1]["esqueletos_holdout_externo_cego"]
    deficits_finais = sum(historico_passagens[-1]["deficit_por_papel"].values())

    return {
        "aprovado": pendencias_finais == 0 and deficits_finais == 0,
        "passagens_executadas": len(historico_passagens),
        "max_passagens": max_passagens,
        "limiar_cosseno": limiar_cosseno,
        "teto_esqueleto_k": teto_esqueleto_k,
        "pendencias_finais": pendencias_finais,
        "historico_passagens": historico_passagens,
        "anotacoes_por_papel": corrente,
    }


def _tokenizar_palavras(texto: str) -> list[str]:
    norm = unicodedata.normalize("NFC", texto).casefold()
    return re.findall(r"[^\W_]+", norm, flags=re.UNICODE)


def _distinct_n(listas_tokens: list[list[str]], n: int) -> float:
    unicos: set[tuple[str, ...]] = set()
    total = 0
    for toks in listas_tokens:
        if len(toks) < n:
            continue
        for i in range(len(toks) - n + 1):
            unicos.add(tuple(toks[i : i + n]))
            total += 1
    return (len(unicos) / total) if total > 0 else 0.0


def extrair_aberturas_proibidas(
    textos: list[str],
    *,
    teto_proporcao: float = 0.02,
    min_ocorrencias: int = 2,
) -> list[str]:
    """Identifica bigramas iniciais acima de ``teto_proporcao`` em ordem de frequência decrescente."""
    if not textos:
        return []
    cont_bi: Counter[str] = Counter()
    for txt in textos:
        toks = _tokenizar_palavras(txt)
        if len(toks) >= 2:
            cont_bi[" ".join(toks[:2])] += 1
    total = float(len(textos))
    proibidas = [
        (gram, qtd)
        for gram, qtd in cont_bi.items()
        if qtd >= min_ocorrencias and (qtd / total) > teto_proporcao
    ]
    proibidas.sort(key=lambda item: (-item[1], item[0]))
    return [gram for gram, _ in proibidas]


def _nn_cosseno_medio(textos: list[str], *, embed_fn: Callable[[list[str]], np.ndarray] | None) -> float:
    if len(textos) < 2:
        return 0.0
    encode = embed_fn or _carregar_embedder_local()
    vecs = _l2_normalize(encode([unicodedata.normalize("NFC", t) for t in textos]))
    if embed_fn is None:
        liberar_cache_embedder()
    n = vecs.shape[0]
    max_sims: list[float] = []
    for ini in range(0, n, 256):
        fim = min(n, ini + 256)
        bloco = vecs[ini:fim] @ vecs.T
        for local_i, global_i in enumerate(range(ini, fim)):
            bloco[local_i, global_i] = -1.0
        max_sims.extend(float(x) for x in bloco.max(axis=1))
    return float(np.mean(max_sims)) if max_sims else 0.0


def calcular_metricas_diversidade_v7(
    textos: list[str],
    *,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Calcula Distinct-2/3, trigramas iniciais, percentis p10/p50/p90 e NN-cosseno médio (ADR-007 v1.1.6)."""
    if not textos:
        return {
            "n": 0,
            "distinct_2": 0.0,
            "distinct_3": 0.0,
            "trajetoria_distinct_2": {},
            "top5_trigramas_iniciais": [],
            "top5_trigramas_iniciais_pct": 0.0,
            "comprimento_palavras": {"p10": 0.0, "p50": 0.0, "p90": 0.0, "media": 0.0},
            "nn_cosseno_medio": 0.0,
        }

    listas = [_tokenizar_palavras(t) for t in textos]
    comprimentos = np.asarray([len(toks) for toks in listas], dtype=float)
    tri_iniciais = Counter(" ".join(toks[:3]) for toks in listas if len(toks) >= 3)
    top5 = [
        {"trigrama": gram, "contagem": qtd, "proporcao": qtd / len(textos)}
        for gram, qtd in tri_iniciais.most_common(5)
    ]
    d2_total = _distinct_n(listas, 2)
    d3_total = _distinct_n(listas, 3)
    d2_ini = _distinct_n(listas[:30], 2)
    d2_fim = _distinct_n(listas[-100:], 2)

    return {
        "n": len(textos),
        "distinct_2": d2_total,
        "distinct_3": d3_total,
        "trajetoria_distinct_2": {
            "primeiros_30": d2_ini,
            "ultimos_100": d2_fim,
            "razao_ultimos_sobre_primeiros": (d2_fim / d2_ini) if d2_ini > 0 else 1.0,
        },
        "top5_trigramas_iniciais": top5,
        "top5_trigramas_iniciais_pct": sum(item["proporcao"] for item in top5),
        "comprimento_palavras": {
            "p10": float(np.percentile(comprimentos, 10)),
            "p50": float(np.percentile(comprimentos, 50)),
            "p90": float(np.percentile(comprimentos, 90)),
            "media": float(np.mean(comprimentos)),
        },
        "nn_cosseno_medio": _nn_cosseno_medio(textos, embed_fn=embed_fn),
    }
