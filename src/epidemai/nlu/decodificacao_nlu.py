"""Decodificação conservadora de BIO, decisões e dependências (arquitetura v8)."""

from __future__ import annotations

import functools
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from .contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Fechado,
    Trecho,
    decisoes_para_versao,
    validar_anotacao,
)
from .grafos_nlu import ordenar_dependencias

MSG_ESTRUTURA = "Não foi possível interpretar a estrutura do pedido; reformule ou detalhe os componentes."
MSG_EXCESSO = "A entrada excede o orçamento aprovado; reduza o histórico ou detalhe o pedido."
MSG_DECISAO = "A decisão de um componente é incerta; esclareça o pedido."
MSG_DEPENDENCIA = "As dependências entre componentes são ambíguas; esclareça a ordem."
MSG_VAZIO = "Não foi possível identificar componentes; reformule o pedido."

_DECISOES_ACIONAVEIS_SELETIVA = frozenset({"executar", "documental"})


def _validar_float_intervalo(
    valor: float | None,
    nome: str,
    *,
    minimo: float | None = None,
    maximo: float | None = None,
    exclusivo_min: bool = False,
    opcional: bool = True,
) -> float | None:
    if valor is None:
        if opcional:
            return None
        raise ValueError(f"{nome} é obrigatório")
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor):
        raise ValueError(f"{nome} deve ser finito")
    val = float(valor)
    if minimo is not None and (val <= minimo if exclusivo_min else val < minimo):
        raise ValueError(f"{nome} fora do intervalo permitido")
    if maximo is not None and val > maximo:
        raise ValueError(f"{nome} fora do intervalo permitido")
    return val


class LimiaresNLU(Fechado):
    bio: float
    decisao: float
    dependencia: float
    margem_dependencia: float

    @field_validator("bio", "decisao", "dependencia")
    @classmethod
    def probabilidade_valida(cls, valor: float) -> float:
        if isinstance(valor, bool) or not math.isfinite(valor) or not 0 <= valor <= 1:
            raise ValueError("limiar deve ser finito e estar em [0, 1]")
        return valor

    @field_validator("margem_dependencia")
    @classmethod
    def margem_valida(cls, valor: float) -> float:
        if isinstance(valor, bool) or not math.isfinite(valor) or valor < 0:
            raise ValueError("margem deve ser finita e não negativa")
        return valor


class PoliticaSeletivaNLU(BaseModel):
    """Política declarativa de predição seletiva com fallback para clarificação/abstenção."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limiar_confianca: float = 0.0
    max_componentes_aceitos: int = 4
    acao_fallback: Literal["clarificar", "abster"] = "clarificar"
    limiar_energia: float | None = None
    aplicar_gate_energia: bool | None = None
    tau_mahalanobis: float | None = None
    limiar_confianca_multi: float | None = None
    preservar_classes_seguras_baixa_confianca: bool | None = None
    preservar_classes_seguras_ood: bool | None = None

    @field_validator(
        "preservar_classes_seguras_baixa_confianca",
        "preservar_classes_seguras_ood",
        "aplicar_gate_energia",
        mode="before",
    )
    @classmethod
    def bool_opcional_valido(cls, valor: bool | None, info) -> bool | None:
        if valor is None:
            return None
        if not isinstance(valor, bool):
            raise ValueError(f"{info.field_name} deve ser booleano")
        return valor

    @field_validator("limiar_energia", mode="before")
    @classmethod
    def energia_valida(cls, valor: float | None) -> float | None:
        return _validar_float_intervalo(valor, "limiar_energia")

    @field_validator("tau_mahalanobis", mode="before")
    @classmethod
    def tau_mahalanobis_valido(cls, valor: float | None) -> float | None:
        return _validar_float_intervalo(valor, "tau_mahalanobis", minimo=0.0, exclusivo_min=True)

    @field_validator("limiar_confianca_multi", mode="before")
    @classmethod
    def confianca_multi_valida(cls, valor: float | None) -> float | None:
        return _validar_float_intervalo(valor, "limiar_confianca_multi", minimo=0.0, maximo=1.0)

    @field_validator("limiar_confianca", mode="before")
    @classmethod
    def confianca_valida(cls, valor: float) -> float:
        res = _validar_float_intervalo(valor, "limiar_confianca", minimo=0.0, maximo=1.0, opcional=False)
        assert res is not None
        return res

    @field_validator("max_componentes_aceitos", mode="before")
    @classmethod
    def max_comp_valido(cls, valor: int) -> int:
        if isinstance(valor, bool) or not isinstance(valor, int) or not 1 <= valor <= 8:
            raise ValueError("max_componentes_aceitos deve ser inteiro em [1, 8]")
        return valor


def validar_temperatura_decisao(temperatura_decisao: float) -> float:
    """Valida escalar positivo finito de Temperature Scaling para logits de decisão."""
    res = _validar_float_intervalo(
        temperatura_decisao, "temperatura_decisao", minimo=0.0, exclusivo_min=True, opcional=False
    )
    assert res is not None
    return res


def _motivo_rejeicao_seletiva(
    n_orig: int,
    conf_f: float,
    politica: PoliticaSeletivaNLU,
    *,
    energia_max: float | None,
    limiar_energia: float | None,
    aplicar_gate_energia: bool | None,
    distancia_mahalanobis: float | None = None,
    tem_acionavel: bool = True,
) -> str | None:
    if n_orig > politica.max_componentes_aceitos:
        return "excesso_componentes"
    limiar_conf = (
        politica.limiar_confianca_multi
        if n_orig > 1 and politica.limiar_confianca_multi is not None
        else politica.limiar_confianca
    )
    if (tem_acionavel or not bool(politica.preservar_classes_seguras_baixa_confianca)) and conf_f < limiar_conf:
        return "baixa_confianca"
    if (
        (tem_acionavel or not bool(politica.preservar_classes_seguras_ood))
        and politica.tau_mahalanobis is not None
        and distancia_mahalanobis is not None
        and float(distancia_mahalanobis) > float(politica.tau_mahalanobis)
    ):
        return "mahalanobis_ood"
    limiar_efetivo = limiar_energia if limiar_energia is not None else politica.limiar_energia
    usar_gate = (
        aplicar_gate_energia
        if aplicar_gate_energia is not None
        else (limiar_energia is not None or bool(politica.aplicar_gate_energia))
    )
    if (
        usar_gate
        and limiar_efetivo is not None
        and energia_max is not None
        and float(energia_max) > float(limiar_efetivo)
    ):
        return "energia_ood"
    return None


def aplicar_politica_seletiva(
    anotacao: AnotacaoNLU,
    *,
    confianca_cadeia: float,
    politica: PoliticaSeletivaNLU,
    energia_max: float | None = None,
    limiar_energia: float | None = None,
    aplicar_gate_energia: bool | None = None,
    distancia_mahalanobis: float | None = None,
) -> tuple[AnotacaoNLU, dict]:
    """Aplica política seletiva auditável sem alterar trechos canônicos quando clarifica."""
    anotacao = validar_anotacao(anotacao)
    conf_f = _validar_float_intervalo(
        confianca_cadeia, "confianca_cadeia", minimo=0.0, maximo=1.0, opcional=False
    )
    assert conf_f is not None
    _validar_float_intervalo(energia_max, "energia_max")
    _validar_float_intervalo(limiar_energia, "limiar_energia")
    _validar_float_intervalo(distancia_mahalanobis, "distancia_mahalanobis", minimo=0.0)
    if not isinstance(politica, PoliticaSeletivaNLU):
        raise ValueError("politica deve ser PoliticaSeletivaNLU")
    if aplicar_gate_energia is not None and not isinstance(aplicar_gate_energia, bool):
        raise ValueError("aplicar_gate_energia deve ser booleano")

    extra_meta: dict[str, float] = {}
    if energia_max is not None:
        extra_meta["energia_max"] = float(energia_max)
    if distancia_mahalanobis is not None:
        extra_meta["distancia_mahalanobis"] = float(distancia_mahalanobis)
    n_orig = len(anotacao.componentes)
    if anotacao.esclarecimento is not None or not anotacao.componentes:
        return anotacao, {
            "aceito_seletivo": False,
            "motivo_roteamento": "absteve_modelo",
            "confianca_cadeia": conf_f,
            "n_componentes_original": n_orig,
            **extra_meta,
        }

    tem_acionavel = any(c.decisao in _DECISOES_ACIONAVEIS_SELETIVA for c in anotacao.componentes)
    motivo = _motivo_rejeicao_seletiva(
        n_orig,
        conf_f,
        politica,
        energia_max=energia_max,
        limiar_energia=limiar_energia,
        aplicar_gate_energia=aplicar_gate_energia,
        distancia_mahalanobis=distancia_mahalanobis,
        tem_acionavel=tem_acionavel,
    )
    if motivo is None:
        return anotacao, {
            "aceito_seletivo": True,
            "motivo_roteamento": "aceito",
            "confianca_cadeia": conf_f,
            "n_componentes_original": n_orig,
            **extra_meta,
        }

    if politica.acao_fallback == "abster":
        ajustada = _clarificar(
            anotacao.entrada,
            "Pedido encaminhado para confirmação por política seletiva.",
            anotacao.versao,
            identificador=anotacao.id,
            familia_id=anotacao.familia_id,
        )
    else:
        ajustada = validar_anotacao(
            AnotacaoNLU(
                versao=anotacao.versao,
                id=anotacao.id,
                familia_id=anotacao.familia_id,
                entrada=anotacao.entrada,
                componentes=[
                    ComponenteNLU(
                        id=comp.id,
                        trecho=comp.trecho,
                        decisao="clarificar",
                        depende_de=list(comp.depende_de),
                    )
                    for comp in anotacao.componentes
                ],
                esclarecimento=None,
            )
        )
    return ajustada, {
        "aceito_seletivo": False,
        "motivo_roteamento": motivo,
        "confianca_cadeia": conf_f,
        "n_componentes_original": n_orig,
        **extra_meta,
    }


def _clarificar(
    entrada: EntradaNLU,
    mensagem: str,
    versao_contrato: str = "2.0.0",
    *,
    identificador: str = "predicao",
    familia_id: str = "nao_atribuida",
) -> AnotacaoNLU:
    return AnotacaoNLU(
        versao=versao_contrato,  # type: ignore[arg-type]
        id=identificador,
        familia_id=familia_id,
        entrada=entrada,
        componentes=[],
        esclarecimento=mensagem,
    )


def _matriz(tensor: Any) -> np.ndarray | None:
    if isinstance(tensor, np.ndarray):
        return tensor
    if hasattr(tensor, "detach") and hasattr(tensor, "cpu") and hasattr(tensor, "numpy"):
        cpu = tensor.detach().cpu()
        if getattr(cpu, "is_floating_point", lambda: False)():
            cpu = cpu.float()
        return np.asarray(cpu.numpy())
    return None


def _softmax_np(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        shifted = x64 - np.max(x64, axis=-1, keepdims=True)
        exp_x = np.exp(shifted)
        return (exp_x / np.sum(exp_x, axis=-1, keepdims=True)).astype(np.float32)


def _log_softmax_np(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        shifted = x64 - np.max(x64, axis=-1, keepdims=True)
        return (shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))).astype(np.float32)


def _logsumexp_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        m = np.max(x64, axis=axis, keepdims=True)
        return (np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(x64 - m), axis=axis))).astype(np.float32)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.where(
            x64 >= 0.0,
            1.0 / (1.0 + np.exp(-x64)),
            np.exp(x64) / (1.0 + np.exp(x64)),
        ).astype(np.float32)


def _tem_ciclo(quantidade: int, arestas: list[tuple[int, int]]) -> bool:
    adjacentes: dict[int, list[int]] = {i: [] for i in range(quantidade)}
    for origem, destino in arestas:
        adjacentes[origem].append(destino)
    try:
        ordenar_dependencias(adjacentes)
        return False
    except ValueError:
        return True


def _decodificar_bio_viterbi(log_probs: np.ndarray) -> list[int]:
    """Decodifica sequência BIO respeitando transições válidas via Viterbi."""
    comprimento = log_probs.shape[0]
    if comprimento == 0:
        return []
    penalidade = -1e9
    viterbi = np.empty((comprimento, 3), dtype=np.float64)
    backpointers = np.zeros((comprimento, 3), dtype=np.int64)
    viterbi[0] = log_probs[0].astype(np.float64) + np.array([0.0, 0.0, penalidade], dtype=np.float64)

    transicao = np.zeros((3, 3), dtype=np.float64)
    transicao[0, 2] = penalidade
    for t in range(1, comprimento):
        scores = viterbi[t - 1][:, None] + transicao + log_probs[t][None, :]
        backpointers[t] = scores.argmax(axis=0)
        viterbi[t] = scores.max(axis=0)

    caminho = [int(viterbi[-1].argmax())]
    for t in range(comprimento - 1, 0, -1):
        caminho.append(int(backpointers[t, caminho[-1]]))
    caminho.reverse()
    return caminho


def _validar_mapa_e_bio(tokens: dict, bio) -> tuple[list[dict], np.ndarray, list[int], list[int]]:
    if tokens.get("excesso"):
        raise ValueError(MSG_EXCESSO)
    mapa = sorted(
        (item for bloco in tokens.get("mapa_tokens", []) for item in bloco if item is not None),
        key=lambda item: item["global"],
    )
    if not mapa or [item["global"] for item in mapa] != list(range(len(mapa))):
        raise ValueError(MSG_ESTRUTURA)

    bio_t = _matriz(bio)
    if bio_t is None or bio_t.ndim != 2 or tuple(bio_t.shape) != (len(mapa), 3) or not np.isfinite(bio_t).all():
        raise ValueError(MSG_ESTRUTURA)

    indices_historico = [i for i, item in enumerate(mapa) if item["fonte"] != "pergunta"]
    indices_pergunta = [i for i, item in enumerate(mapa) if item["fonte"] == "pergunta"]
    if not indices_pergunta or indices_pergunta != list(range(indices_pergunta[0], indices_pergunta[-1] + 1)):
        raise ValueError(MSG_ESTRUTURA)
    return mapa, bio_t, indices_historico, indices_pergunta


def _mascarar_historico_bio(
    bio: np.ndarray,
    indices_historico: list[int],
    indices_pergunta: list[int],
    limiar_bio: float,
) -> tuple[np.ndarray, np.ndarray]:
    if indices_historico and indices_pergunta[0] > 0:
        bio = bio.copy()
        mascara_hist = np.array([10.0, -10.0, -10.0], dtype=bio.dtype)
        for idx_hist in indices_historico:
            bio[idx_hist] = mascara_hist
        p0 = indices_pergunta[0]
        if not np.allclose(bio[p0], np.broadcast_to(bio[p0, :1], (3,))):
            bio[p0, 1] = float(_logsumexp_np(bio[p0, 1:]))
            bio[p0, 2] = -10.0

    probabilidades_bio = _softmax_np(bio)
    if not np.isfinite(probabilidades_bio).all():
        raise ValueError(MSG_ESTRUTURA)
    for idx_hist in indices_historico:
        classe_hist = int(probabilidades_bio[idx_hist].argmax())
        if classe_hist in (1, 2) and float(probabilidades_bio[idx_hist].max()) >= limiar_bio:
            raise ValueError(MSG_ESTRUTURA)
    return bio, probabilidades_bio


def _agrupar_spans_bio(
    rotulos: list[int],
    probabilidades_bio: np.ndarray,
    limiar_bio: float,
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    inicio = None
    for posicao, rotulo in enumerate(rotulos):
        if rotulo == 1:
            if inicio is not None:
                spans.append((inicio, posicao))
            inicio = posicao
        elif rotulo == 2:
            if inicio is None:
                raise ValueError(MSG_ESTRUTURA)
        elif inicio is not None:
            spans.append((inicio, posicao))
            inicio = None
    if inicio is not None:
        spans.append((inicio, len(rotulos)))
    if not spans:
        raise ValueError(MSG_VAZIO)

    piso_token = max(limiar_bio * 0.5, 1e-6)
    for comeco, fim in spans:
        probs_span = [float(probabilidades_bio[pos, rotulos[pos]].item()) for pos in range(comeco, fim)]
        if min(probs_span) < piso_token or (sum(probs_span) / (fim - comeco)) < limiar_bio:
            raise ValueError(MSG_ESTRUTURA)
    return spans


def _token_contiguo_palavra(anterior: dict, posterior: dict) -> bool:
    return (
        anterior["fonte"] == "pergunta"
        and posterior["fonte"] == "pergunta"
        and anterior["fim"] == posterior["inicio"]
        and anterior["texto"][-1:].isalnum()
        and posterior["texto"][:1].isalnum()
    )


def _normalizar_bordas_spans(spans: list[tuple[int, int]], mapa: list[dict]) -> list[tuple[int, int]]:
    spans_normalizados: list[tuple[int, int]] = []
    for comeco, fim in spans:
        while comeco > 0 and _token_contiguo_palavra(mapa[comeco - 1], mapa[comeco]):
            comeco -= 1
        while fim < len(mapa) and _token_contiguo_palavra(mapa[fim - 1], mapa[fim]):
            fim += 1
        while comeco < fim and not mapa[comeco]["texto"].strip(".,;:?! \t\n"):
            comeco += 1
        while fim > comeco and not mapa[fim - 1]["texto"].strip(".,;:?! \t\n"):
            fim -= 1
        if comeco < fim:
            spans_normalizados.append((comeco, fim))
    if not spans_normalizados:
        raise ValueError(MSG_VAZIO)
    return spans_normalizados


def _validar_trechos_spans(
    spans: list[tuple[int, int]],
    mapa: list[dict],
    entrada: EntradaNLU,
) -> list[tuple[int, int]]:
    trechos: list[tuple[int, int, str]] = []
    for comeco, fim in spans:
        itens = mapa[comeco:fim]
        if any(item["fonte"] != "pergunta" for item in itens):
            raise ValueError(MSG_ESTRUTURA)
        char_inicio, char_fim = itens[0]["inicio"], itens[-1]["fim"]
        if not (0 <= char_inicio < char_fim <= len(entrada.pergunta)):
            raise ValueError(MSG_ESTRUTURA)
        texto = entrada.pergunta[char_inicio:char_fim]
        if not texto.strip():
            raise ValueError(MSG_ESTRUTURA)
        trechos.append((char_inicio, char_fim, texto))

    ordenados = sorted(trechos)
    if trechos != ordenados:
        raise ValueError(MSG_ESTRUTURA)
    for anterior, atual in zip(ordenados, ordenados[1:], strict=False):
        if anterior[1] > atual[0]:
            raise ValueError(MSG_ESTRUTURA)
    return spans


def extrair_spans(entrada: EntradaNLU, tokens: dict, bio, limiares: LimiaresNLU) -> list[tuple[int, int]]:
    """Valida BIO via Viterbi restrito; retorna índices globais de tokens ou erro."""
    mapa, bio_t, indices_historico, indices_pergunta = _validar_mapa_e_bio(tokens, bio)
    bio_t, probabilidades_bio = _mascarar_historico_bio(
        bio_t, indices_historico, indices_pergunta, limiares.bio
    )
    rotulos_pergunta = _decodificar_bio_viterbi(_log_softmax_np(bio_t[indices_pergunta]))
    probs_caminho = [
        float(probabilidades_bio[idx_global, rotulo].item())
        for idx_global, rotulo in zip(indices_pergunta, rotulos_pergunta, strict=True)
    ]
    if (sum(probs_caminho) / len(probs_caminho)) < limiares.bio:
        raise ValueError(MSG_ESTRUTURA)

    rotulos = [0] * len(mapa)
    for idx_global, rotulo in zip(indices_pergunta, rotulos_pergunta, strict=True):
        rotulos[idx_global] = rotulo

    spans = _agrupar_spans_bio(rotulos, probabilidades_bio, limiares.bio)
    spans = _normalizar_bordas_spans(spans, mapa)
    return _validar_trechos_spans(spans, mapa, entrada)


@functools.lru_cache(maxsize=8)
def _dags_validos(quantidade: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Enumera todos os DAGs possíveis para 1..4 componentes (1, 3, 25, 543)."""
    if not 1 <= quantidade <= 4:
        raise ValueError("enumeração exata de DAGs requer 1 a 4 componentes")
    if quantidade == 1:
        return ((),)
    pares = [(dep, pre) for dep in range(quantidade) for pre in range(quantidade) if dep != pre]
    return tuple(
        tuple(arestas)
        for mascara in range(1 << len(pares))
        if not _tem_ciclo(
            quantidade,
            arestas := [pares[i] for i in range(len(pares)) if (mascara >> i) & 1],
        )
    )


def _logit_calibrado(prob: float, tau: float) -> float:
    p = min(max(float(prob), 1e-6), 1.0 - 1e-6)
    t = min(max(float(tau), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p)) - math.log(t / (1.0 - t))


def _melhor_dag_global(probabilidades_dependencia: np.ndarray, tau: float) -> tuple[tuple[int, int], ...]:
    quantidade = int(probabilidades_dependencia.shape[0])
    if quantidade <= 1:
        return ()
    pesos = {
        (dep, pre): _logit_calibrado(float(probabilidades_dependencia[dep, pre].item()), tau)
        for dep in range(quantidade)
        for pre in range(quantidade)
        if dep != pre
    }
    return max(
        _dags_validos(quantidade),
        key=lambda dag: (round(sum(pesos[aresta] for aresta in dag), 12), -len(dag)),
    )


def _pares_fronteira_dag(quantidade: int, dag: tuple[tuple[int, int], ...]) -> list[tuple[int, int]]:
    presentes = set(dag)
    return [
        (dep, pre)
        for dep in range(quantidade)
        for pre in range(quantidade)
        if dep != pre and ((dep, pre) in presentes or not _tem_ciclo(quantidade, [*dag, (dep, pre)]))
    ]


def _confianca_arestas_saida(
    dependencias: np.ndarray,
    *,
    limiares: LimiaresNLU | None,
    modo_confianca: str,
) -> float:
    n = int(dependencias.shape[0])
    if n <= 1:
        return 1.0
    probs_dep = _sigmoid_np(dependencias)
    if modo_confianca == "margem_dag" and n <= 4:
        tau = limiares.dependencia if limiares is not None else 0.5
        melhor = _melhor_dag_global(probs_dep, tau)
        margens = [
            ((p - tau) / max(1.0 - tau, 1e-6)) if p >= tau else ((tau - p) / max(tau, 1e-6))
            for dep, pre in _pares_fronteira_dag(n, melhor)
            for p in (float(probs_dep[dep, pre].item()),)
        ]
        return min(margens) if margens else 1.0
    tau_ref = (limiares.dependencia if limiares is not None else 0.5) if modo_confianca == "margem_dag" else 0.5
    off = probs_dep[~np.eye(n, dtype=bool)]
    return float(np.abs(off - tau_ref).min()) * 2.0


def calcular_energia_decisoes(
    saidas: dict,
    spans: list[tuple[int, int]],
    *,
    temperatura_decisao: float = 1.0,
) -> float | None:
    """Calcula a energia livre máxima ($-T \\log \\sum_c e^{z_c/T}$) entre os spans previstos."""
    temp = validar_temperatura_decisao(temperatura_decisao)
    if not isinstance(saidas, dict) or not spans:
        return None
    decisoes = _matriz(saidas.get("decisoes"))
    if decisoes is None or decisoes.ndim != 2 or decisoes.shape[0] != len(spans) or not np.isfinite(decisoes).all():
        return None
    energias = -temp * _logsumexp_np(decisoes.astype(np.float64) / temp, axis=-1)
    return float(np.max(energias))


def extrair_embedding_pergunta(estados: Any, tokens: dict) -> np.ndarray | None:
    """Extrai o embedding médio dos tokens da pergunta antes das cabeças relacionais."""
    mat = _matriz(estados)
    if mat is None or mat.ndim != 2 or mat.shape[0] == 0 or not np.isfinite(mat).all():
        return None
    indices = [
        item["global"]
        for bloco in tokens.get("mapa_tokens", ())
        for item in bloco
        if item is not None and item.get("fonte") == "pergunta"
    ]
    if not indices or max(indices) >= mat.shape[0] or min(indices) < 0:
        return None
    return np.mean(mat[indices].astype(np.float32, copy=False), axis=0)


def calcular_distancia_mahalanobis(
    embedding_pergunta: Any,
    mahalanobis_ood: dict[str, Any] | None,
) -> float | None:
    """Calcula a distância mínima de Mahalanobis entre classes com covariância compartilhada."""
    if not isinstance(mahalanobis_ood, dict):
        return None
    vec = _matriz(embedding_pergunta)
    medias = _matriz(mahalanobis_ood.get("medias"))
    precisao = _matriz(mahalanobis_ood.get("precisao"))
    if vec is None or medias is None or precisao is None:
        return None
    vec2 = vec.reshape(1, -1) if vec.ndim == 1 else vec
    if vec2.ndim != 2 or vec2.shape[0] != 1 or medias.ndim != 2 or precisao.ndim != 2:
        return None
    dim = vec2.shape[1]
    if medias.shape[0] == 0 or medias.shape[1] != dim or tuple(precisao.shape) != (dim, dim):
        return None
    if not (np.isfinite(vec2).all() and np.isfinite(medias).all() and np.isfinite(precisao).all()):
        return None
    v64 = vec2.astype(np.float64)
    if bool(mahalanobis_ood.get("normalizar_l2", False)):
        norma = float(np.linalg.norm(v64))
        if not math.isfinite(norma) or norma <= 1e-12:
            return None
        v64 = v64 / norma
    diff = v64 - medias.astype(np.float64)
    quad = np.sum((diff @ precisao.astype(np.float64)) * diff, axis=-1)
    return float(math.sqrt(max(0.0, float(np.min(quad)))))


def calcular_confianca_saidas(
    saidas: dict,
    spans: list[tuple[int, int]],
    *,
    limiares: LimiaresNLU | None = None,
    modo_confianca: str = "minimo",
    temperatura_decisao: float = 1.0,
) -> float:
    """Escore de confiança ∈ [0, 1] entre BIO dos spans, decisões e arestas."""
    if modo_confianca not in ("minimo", "margem_dag", "margem_decisao"):
        raise ValueError("modo_confianca inválido")
    temp = validar_temperatura_decisao(temperatura_decisao)
    if not isinstance(saidas, dict) or not spans:
        return 0.0
    bio = _matriz(saidas.get("bio"))
    decisoes = _matriz(saidas.get("decisoes"))
    dependencias = _matriz(saidas.get("dependencias"))
    if bio is None or decisoes is None or dependencias is None:
        return 0.0
    if not (np.isfinite(bio).all() and np.isfinite(decisoes).all() and np.isfinite(dependencias).all()):
        return 0.0
    if decisoes.shape[0] != len(spans) or tuple(dependencias.shape) != (len(spans), len(spans)):
        return 0.0

    probs_bio = _softmax_np(bio).max(axis=-1)
    min_bio = min(float(probs_bio[inicio:fim].min()) for inicio, fim in spans if 0 <= inicio < fim <= probs_bio.shape[0])
    probs_dec = _softmax_np(decisoes.astype(np.float64) / temp)
    if modo_confianca == "margem_decisao" and probs_dec.shape[1] >= 2:
        ordenadas = np.sort(probs_dec, axis=-1)
        min_dec = float((ordenadas[:, -1] - ordenadas[:, -2]).min())
    else:
        min_dec = float(probs_dec.max(axis=-1).min())
    modo_aresta = "margem_dag" if modo_confianca in ("margem_dag", "margem_decisao") else "minimo"
    min_edge = _confianca_arestas_saida(dependencias, limiares=limiares, modo_confianca=modo_aresta)
    return max(0.0, min(1.0, min(min_bio, min_dec, min_edge)))


def _decodificar_decisoes(
    decisoes: np.ndarray | None,
    quantidade: int,
    limiares: LimiaresNLU,
    *,
    versao_contrato: str = "2.0.0",
    temperatura_decisao: float = 1.0,
) -> list[int]:
    temp = validar_temperatura_decisao(temperatura_decisao)
    rotulos_contrato = decisoes_para_versao(versao_contrato)
    if decisoes is None or decisoes.ndim != 2 or tuple(decisoes.shape) != (quantidade, len(rotulos_contrato)):
        raise ValueError(MSG_ESTRUTURA)
    probabilidades = _softmax_np(decisoes.astype(np.float64) / temp)
    if not np.isfinite(probabilidades).all():
        raise ValueError(MSG_DECISAO)
    if float(probabilidades.max(axis=-1).min()) < limiares.decisao:
        raise ValueError(MSG_DECISAO)
    return probabilidades.argmax(axis=-1).tolist()


def _deve_checar_margem_aresta(dependente: int, classes_decisao: list[int] | None) -> bool:
    if classes_decisao is None:
        return True
    rotulos = decisoes_para_versao("2.0.0")
    return classes_decisao[dependente] in {rotulos.index("executar"), rotulos.index("documental")}


def _decodificar_arestas_dag(
    probabilidades_dependencia: np.ndarray,
    limiares: LimiaresNLU,
    *,
    classes_decisao: list[int] | None = None,
) -> list[tuple[int, int]]:
    """Seleciona DAG ótimo global até 4 componentes ou DAG guloso acima de 4."""
    quantidade = int(probabilidades_dependencia.shape[0])
    if quantidade <= 4:
        melhor = _melhor_dag_global(probabilidades_dependencia, limiares.dependencia)
        for dep, pre in _pares_fronteira_dag(quantidade, melhor):
            if not _deve_checar_margem_aresta(dep, classes_decisao):
                continue
            if abs(float(probabilidades_dependencia[dep, pre].item()) - limiares.dependencia) <= limiares.margem_dependencia:
                raise ValueError(MSG_DEPENDENCIA)
        return list(melhor)

    candidatas: list[tuple[float, int, int]] = []
    for dep in range(quantidade):
        checar_margem = _deve_checar_margem_aresta(dep, classes_decisao)
        for pre in range(quantidade):
            if dep == pre:
                continue
            prob = float(probabilidades_dependencia[dep, pre])
            if checar_margem and abs(prob - limiares.dependencia) <= limiares.margem_dependencia:
                raise ValueError(MSG_DEPENDENCIA)
            if prob > limiares.dependencia:
                candidatas.append((prob, dep, pre))

    candidatas.sort(key=lambda item: (-item[0], item[1], item[2]))
    arestas_dag: list[tuple[int, int]] = []
    for _, dep, pre in candidatas:
        if not _tem_ciclo(quantidade, [*arestas_dag, (dep, pre)]):
            arestas_dag.append((dep, pre))
    return arestas_dag


def decodificar(
    entrada: EntradaNLU,
    tokens: dict,
    saidas: dict,
    limiares: LimiaresNLU,
    *,
    versao_contrato: str = "2.0.0",
    temperatura_decisao: float = 1.0,
) -> AnotacaoNLU:
    """Converte saídas do modelo em anotação ou esclarecimento conservador."""
    decisoes_contrato = decisoes_para_versao(versao_contrato)
    try:
        spans = extrair_spans(entrada, tokens, saidas.get("bio"), limiares)
    except ValueError as erro:
        return _clarificar(entrada, str(erro), versao_contrato)
    mapa = sorted(
        (item for bloco in tokens["mapa_tokens"] for item in bloco if item is not None),
        key=lambda item: item["global"],
    )
    trechos = [
        (mapa[i]["inicio"], mapa[j - 1]["fim"], entrada.pergunta[mapa[i]["inicio"]:mapa[j - 1]["fim"]])
        for i, j in spans
    ]

    try:
        classes = _decodificar_decisoes(
            _matriz(saidas.get("decisoes")),
            len(trechos),
            limiares,
            versao_contrato=versao_contrato,
            temperatura_decisao=temperatura_decisao,
        )
        dependencias = _matriz(saidas.get("dependencias"))
        quantidade = len(trechos)
        if dependencias is None or dependencias.ndim != 2 or tuple(dependencias.shape) != (quantidade, quantidade):
            raise ValueError(MSG_ESTRUTURA)
        probabilidades_dependencia = _sigmoid_np(dependencias)
        if not np.isfinite(probabilidades_dependencia).all():
            raise ValueError(MSG_DEPENDENCIA)
        arestas = _decodificar_arestas_dag(probabilidades_dependencia, limiares, classes_decisao=classes)
    except ValueError as erro:
        return _clarificar(entrada, str(erro), versao_contrato)

    componentes = [
        ComponenteNLU(
            id=f"c{indice}",
            trecho=Trecho(fonte="pergunta", inicio=char_inicio, fim=char_fim, texto=texto),
            decisao=decisoes_contrato[classes[indice]],  # type: ignore[arg-type]
            depende_de=[f"c{pre}" for dep, pre in sorted(arestas) if dep == indice],
        )
        for indice, (char_inicio, char_fim, texto) in enumerate(trechos)
    ]
    return AnotacaoNLU(
        versao=versao_contrato,  # type: ignore[arg-type]
        id="predicao",
        familia_id="nao_atribuida",
        entrada=entrada,
        componentes=componentes,
        esclarecimento=None,
    )
