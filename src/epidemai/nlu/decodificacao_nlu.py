"""Decodificação conservadora de BIO, decisões e dependências.

Qualquer sinal insuficiente vira esclarecimento global nesta primeira versão.
Nenhum resultado externo, SQL ou autorização é criado aqui.
"""

from __future__ import annotations

import functools
import math
import re
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from .canon_trecho_nlu import (
    _sanear_regra_ponte,
    _sanear_regra_preambulo,
    _sanear_regra_verbo,
    normalizar_trecho,
    trecho_canonico,
)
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
from .pedidos_mistos import Componente, PedidoMisto

MSG_ESTRUTURA = "Não foi possível interpretar a estrutura do pedido; reformule ou detalhe os componentes."
MSG_EXCESSO = "A entrada excede o orçamento aprovado; reduza o histórico ou detalhe o pedido."
MSG_DECISAO = "A decisão de um componente é incerta; esclareça o pedido."
MSG_DEPENDENCIA = "As dependências entre componentes são ambíguas; esclareça a ordem."
MSG_CICLO = "As dependências entre componentes formam um ciclo; esclareça o pedido."
MSG_VAZIO = "Não foi possível identificar componentes; reformule o pedido."

JUSTIFICATIVAS = {
    "executar": "Interpretação descritiva; execução sujeita a contrato, autorização e validação externos.",
    "clarificar": "Há lacuna que o usuário pode resolver antes de prosseguir.",
    "fora_escopo": "O pedido está fora do escopo de tarefa.",
    "nao_respondível": "A informação exigida está estruturalmente indisponível na fonte permitida.",
    "documental": "Interpretação documental; resposta sujeita à recuperação e verificação em fontes normativas.",
}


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
    tau_knn: float | None = None
    knn_k: int | None = None
    tau_mahalanobis: float | None = None
    limiar_confianca_multi: float | None = None
    preservar_classes_seguras_baixa_confianca: bool | None = None
    preservar_classes_seguras_ood: bool | None = None

    @field_validator("preservar_classes_seguras_baixa_confianca", mode="before")
    @classmethod
    def preservar_classes_seguras_valido(cls, valor: bool | None) -> bool | None:
        if valor is None:
            return None
        if not isinstance(valor, bool):
            raise ValueError("preservar_classes_seguras_baixa_confianca deve ser booleano")
        return valor

    @field_validator("preservar_classes_seguras_ood", mode="before")
    @classmethod
    def preservar_classes_seguras_ood_valido(cls, valor: bool | None) -> bool | None:
        if valor is None:
            return None
        if not isinstance(valor, bool):
            raise ValueError("preservar_classes_seguras_ood deve ser booleano")
        return valor

    @field_validator("aplicar_gate_energia", mode="before")
    @classmethod
    def gate_energia_valido(cls, valor: bool | None) -> bool | None:
        if valor is None:
            return None
        if not isinstance(valor, bool):
            raise ValueError("aplicar_gate_energia deve ser booleano")
        return valor

    @field_validator("limiar_energia", mode="before")
    @classmethod
    def energia_valida(cls, valor: float | None) -> float | None:
        if valor is None:
            return None
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor):
            raise ValueError("limiar_energia deve ser finito")
        return float(valor)

    @field_validator("tau_knn", mode="before")
    @classmethod
    def tau_knn_valido(cls, valor: float | None) -> float | None:
        if valor is None:
            return None
        if (
            isinstance(valor, bool)
            or not isinstance(valor, (int, float))
            or not math.isfinite(valor)
            or not 0.0 <= valor <= 2.0
        ):
            raise ValueError("tau_knn deve ser finito e estar em [0, 2]")
        return float(valor)

    @field_validator("knn_k", mode="before")
    @classmethod
    def knn_k_valido(cls, valor: int | None) -> int | None:
        if valor is None:
            return None
        if isinstance(valor, bool) or not isinstance(valor, int) or valor < 1:
            raise ValueError("knn_k deve ser inteiro >= 1")
        return valor

    @field_validator("tau_mahalanobis", mode="before")
    @classmethod
    def tau_mahalanobis_valido(cls, valor: float | None) -> float | None:
        if valor is None:
            return None
        if (
            isinstance(valor, bool)
            or not isinstance(valor, (int, float))
            or not math.isfinite(valor)
            or valor <= 0.0
        ):
            raise ValueError("tau_mahalanobis deve ser finito e > 0")
        return float(valor)

    @field_validator("limiar_confianca_multi", mode="before")
    @classmethod
    def confianca_multi_valida(cls, valor: float | None) -> float | None:
        if valor is None:
            return None
        if (
            isinstance(valor, bool)
            or not isinstance(valor, (int, float))
            or not math.isfinite(valor)
            or not 0.0 <= valor <= 1.0
        ):
            raise ValueError("limiar_confianca_multi deve ser finito e estar em [0, 1]")
        return float(valor)

    @field_validator("limiar_confianca", mode="before")
    @classmethod
    def confianca_valida(cls, valor: float) -> float:
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor) or not 0.0 <= valor <= 1.0:
            raise ValueError("limiar_confianca deve ser finito e estar em [0, 1]")
        return float(valor)

    @field_validator("max_componentes_aceitos", mode="before")
    @classmethod
    def max_comp_valido(cls, valor: int) -> int:
        if isinstance(valor, bool) or not isinstance(valor, int) or not 1 <= valor <= 8:
            raise ValueError("max_componentes_aceitos deve ser inteiro em [1, 8]")
        return valor


def validar_temperatura_decisao(temperatura_decisao: float) -> float:
    """Valida escalar positivo finito de Temperature Scaling para logits de decisão."""
    if (
        isinstance(temperatura_decisao, bool)
        or not isinstance(temperatura_decisao, (int, float))
        or not math.isfinite(temperatura_decisao)
        or temperatura_decisao <= 0.0
    ):
        raise ValueError("temperatura_decisao deve ser finita e > 0")
    return float(temperatura_decisao)


def _validar_dist_nao_negativa(valor: float | None, nome: str) -> None:
    if valor is not None and (
        isinstance(valor, bool)
        or not isinstance(valor, (int, float))
        or not math.isfinite(valor)
        or valor < 0.0
    ):
        raise ValueError(f"{nome} deve ser finita e não negativa")


def _validar_entrada_politica_seletiva(
    confianca_cadeia: float,
    politica: PoliticaSeletivaNLU,
    energia_max: float | None,
    limiar_energia: float | None,
    aplicar_gate_energia: bool | None,
    distancia_knn: float | None = None,
    distancia_mahalanobis: float | None = None,
) -> float:
    if (
        isinstance(confianca_cadeia, bool)
        or not isinstance(confianca_cadeia, (int, float))
        or not math.isfinite(confianca_cadeia)
        or not 0.0 <= confianca_cadeia <= 1.0
    ):
        raise ValueError("confianca_cadeia deve estar em [0, 1]")
    for nome_eng, val_eng in (("energia_max", energia_max), ("limiar_energia", limiar_energia)):
        if val_eng is not None and (
            isinstance(val_eng, bool) or not isinstance(val_eng, (int, float)) or not math.isfinite(val_eng)
        ):
            raise ValueError(f"{nome_eng} deve ser finito")
    _validar_dist_nao_negativa(distancia_knn, "distancia_knn")
    _validar_dist_nao_negativa(distancia_mahalanobis, "distancia_mahalanobis")
    if not isinstance(politica, PoliticaSeletivaNLU):
        raise ValueError("politica deve ser PoliticaSeletivaNLU")
    if aplicar_gate_energia is not None and not isinstance(aplicar_gate_energia, bool):
        raise ValueError("aplicar_gate_energia deve ser booleano")
    return float(confianca_cadeia)


_DECISOES_ACIONAVEIS_SELETIVA = frozenset({"executar", "documental"})


def _tem_componente_acionavel(anotacao: AnotacaoNLU) -> bool:
    return any(c.decisao in _DECISOES_ACIONAVEIS_SELETIVA for c in anotacao.componentes)


def _motivo_rejeicao_seletiva(
    n_orig: int,
    conf_f: float,
    politica: PoliticaSeletivaNLU,
    *,
    energia_max: float | None,
    limiar_energia: float | None,
    aplicar_gate_energia: bool | None,
    distancia_knn: float | None = None,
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
    exigir_conf = tem_acionavel or not bool(politica.preservar_classes_seguras_baixa_confianca)
    if exigir_conf and conf_f < limiar_conf:
        return "baixa_confianca"
    exigir_ood = tem_acionavel or not bool(politica.preservar_classes_seguras_ood)
    if (
        exigir_ood
        and politica.tau_mahalanobis is not None
        and distancia_mahalanobis is not None
        and float(distancia_mahalanobis) > float(politica.tau_mahalanobis)
    ):
        return "mahalanobis_ood"
    if (
        politica.tau_knn is not None
        and distancia_knn is not None
        and float(distancia_knn) > float(politica.tau_knn)
    ):
        return "knn_ood"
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
    distancia_knn: float | None = None,
    distancia_mahalanobis: float | None = None,
) -> tuple[AnotacaoNLU, dict]:
    """Aplica política seletiva auditável sem alterar trechos canônicos quando clarifica."""
    anotacao = validar_anotacao(anotacao)
    conf_f = _validar_entrada_politica_seletiva(
        confianca_cadeia,
        politica,
        energia_max,
        limiar_energia,
        aplicar_gate_energia,
        distancia_knn,
        distancia_mahalanobis,
    )

    extra_meta: dict[str, float] = {}
    if energia_max is not None:
        extra_meta["energia_max"] = float(energia_max)
    if distancia_knn is not None:
        extra_meta["distancia_knn"] = float(distancia_knn)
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

    motivo = _motivo_rejeicao_seletiva(
        n_orig,
        conf_f,
        politica,
        energia_max=energia_max,
        limiar_energia=limiar_energia,
        aplicar_gate_energia=aplicar_gate_energia,
        distancia_knn=distancia_knn,
        distancia_mahalanobis=distancia_mahalanobis,
        tem_acionavel=_tem_componente_acionavel(anotacao),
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
        ajustada = AnotacaoNLU(
            versao=anotacao.versao,
            id=anotacao.id,
            familia_id=anotacao.familia_id,
            entrada=anotacao.entrada,
            componentes=[],
            esclarecimento="Pedido encaminhado para confirmação por política seletiva.",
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


def _clarificar(entrada: EntradaNLU, mensagem: str, versao_contrato: str = "1.0.0") -> AnotacaoNLU:
    return AnotacaoNLU(
        versao=versao_contrato, id="predicao", familia_id="nao_atribuida",
        entrada=entrada, componentes=[], esclarecimento=mensagem,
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

    mascara_inicio = np.array([0.0, 0.0, penalidade], dtype=np.float64)
    viterbi[0] = log_probs[0].astype(np.float64) + mascara_inicio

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
    mapa = [
        item
        for bloco in tokens.get("mapa_tokens", [])
        for item in bloco
        if item is not None
    ]
    mapa.sort(key=lambda item: item["global"])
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
    if quantidade < 1 or quantidade > 4:
        raise ValueError("enumeração exata de DAGs requer 1 a 4 componentes")
    if quantidade == 1:
        return ((),)
    pares = [(dep, pre) for dep in range(quantidade) for pre in range(quantidade) if dep != pre]
    validos: list[tuple[tuple[int, int], ...]] = []
    for mascara in range(1 << len(pares)):
        arestas = [pares[i] for i in range(len(pares)) if (mascara >> i) & 1]
        if not _tem_ciclo(quantidade, arestas):
            validos.append(tuple(arestas))
    return tuple(validos)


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
    fronteira: list[tuple[int, int]] = []
    for dep in range(quantidade):
        for pre in range(quantidade):
            if dep == pre:
                continue
            aresta = (dep, pre)
            if aresta in presentes or not _tem_ciclo(quantidade, [*dag, aresta]):
                fronteira.append(aresta)
    return fronteira


def _confianca_arestas_margem_dag(probs_dep: np.ndarray, tau: float) -> float:
    n = int(probs_dep.shape[0])
    if n <= 1:
        return 1.0
    if n > 4:
        off = probs_dep[~np.eye(n, dtype=bool)]
        return float(np.abs(off - tau).min()) * 2.0
    melhor = _melhor_dag_global(probs_dep, tau)
    margens: list[float] = []
    for dep, pre in _pares_fronteira_dag(n, melhor):
        p = float(probs_dep[dep, pre].item())
        margens.append(((p - tau) / max(1.0 - tau, 1e-6)) if p >= tau else ((tau - p) / max(tau, 1e-6)))
    return min(margens) if margens else 1.0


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
    if modo_confianca == "margem_dag":
        tau = limiares.dependencia if limiares is not None else 0.5
        return _confianca_arestas_margem_dag(probs_dep, tau)
    off = probs_dep[~np.eye(n, dtype=bool)]
    return float(np.abs(off - 0.5).min()) * 2.0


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


def calcular_distancia_knn(
    embeddings_spans: Any,
    knn_bank: Any,
    *,
    k: int = 10,
) -> float | None:
    """Calcula a distância cosseno máxima ao k-ésimo vizinho mais próximo no ``knn_bank``."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k deve ser inteiro >= 1")
    embs = _matriz(embeddings_spans)
    bank = _matriz(knn_bank)
    if embs is None or bank is None or embs.ndim != 2 or bank.ndim != 2:
        return None
    if embs.shape[0] == 0 or bank.shape[0] == 0 or embs.shape[1] != bank.shape[1]:
        return None
    if not (np.isfinite(embs).all() and np.isfinite(bank).all()):
        return None
    embs_f = embs.astype(np.float32, copy=False)
    bank_f = bank.astype(np.float32, copy=False)
    embs_norm = embs_f / np.maximum(np.linalg.norm(embs_f, axis=-1, keepdims=True), 1e-12)
    bank_norm = bank_f / np.maximum(np.linalg.norm(bank_f, axis=-1, keepdims=True), 1e-12)
    sims = embs_norm @ bank_norm.T
    k_ef = min(k, bank_norm.shape[0])
    k_sims = np.partition(sims, -k_ef, axis=1)[:, -k_ef]
    dists = np.clip(1.0 - k_sims, 0.0, 2.0)
    return float(np.max(dists))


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


_CONECTIVOS_ISOLADOS = frozenset({"agora", "a", "e", "depois", "então", "também", "assim"})
_REGEX_PONTE_CURTA = re.compile(
    r"^(?:e\s+)?(?:a partir|com base|juntando|comparando|combinando|cruzando|integrando|somando|usando|"
    r"dentro|sobre|quanto|com (?:esse|essa|esses|essas|isso|tal|ambos)|unindo|confrontando|consolidando|"
    r"relacionando|reunindo|agregando|considerando|de posse|diante|tendo|frente|à luz|"
    r"para (?:tais|esses|essas|estes|estas)\s+\w+|"
    r"para (?:identificar|calcular|estimar|avaliar|verificar|determinar|descobrir|chegar a))\b",
    re.IGNORECASE,
)
_RE_VERBO_AUTOS = re.compile(
    r"^(?:junte-se|autue-se|arquive-se|encaminhe-se|remeta-se|solicita-se|requisita-se)$",
    re.IGNORECASE,
)
_RE_AOS_AUTOS = re.compile(r"^\s+aos\s+autos\s+$", re.IGNORECASE)
_RE_INICIO_VINHETA = re.compile(r"^(?:paciente|tem\s+muita\s+gente)\b", re.IGNORECASE)
_RE_PREAMBULO_CLINICO = re.compile(
    r"\b(?:paciente|anos|upa|pa|triagem|febre|dispneia|saturando|acidente|picada|soro|tomar)\b",
    re.IGNORECASE,
)
_RE_PISTA_DIAMANTE_RAZAO = re.compile(
    r"\b(?:letalidade|propor[cç][aã]o|raz[aã]o|coeficiente|taxa\s+de\s+mortalidade|"
    r"sobre\s+o\s+total|sobre\s+ess[ea]s|entre\s+ambos|entre\s+eles|entre\s+elas|"
    r"ambos\s+os|ambas\s+as|as\s+duas|os\s+dois|as\s+tr[eê]s|os\s+tr[eê]s|"
    r"cruze|cruzando|combinando|integrando|somando|subtraindo|dividindo|diferen[cç]a\s+proporcional)\b",
    re.IGNORECASE,
)
_RE_DIAMANTE_LETALIDADE = re.compile(
    r"\b(?:letalidade|propor[cç][aã]o\s+d[eo]s?\s+.*?\s+sobre)\b",
    re.IGNORECASE,
)


def _detectar_fragmentos_especiais_v6(
    entrada: EntradaNLU,
    trechos: list[tuple[int, int, str]],
    indices_ponte: set[int],
) -> tuple[set[int], bool]:
    """Detecta preâmbulo clínico descartável ou verbo 'aos autos' cindido em c0."""
    atualizados = set(indices_ponte)
    fundir_autos = False
    if len(trechos) == 2 and not atualizados:
        (_i0, f0, t0), (i1, f1, t1) = trechos[0], trechos[1]
        gap = entrada.pergunta[f0:i1]
        tem_marcador = ":" in gap or bool(_RE_INICIO_VINHETA.match(entrada.pergunta.strip()))
        tem_interrogacao = t1.strip().endswith("?") or entrada.pergunta[f1:].strip().startswith("?")
        if (
            tem_interrogacao
            and not t0.strip().endswith("?")
            and tem_marcador
            and _RE_PREAMBULO_CLINICO.search(entrada.pergunta[:i1])
        ):
            atualizados = {0}
    if len(trechos) >= 2 and 0 not in atualizados:
        (_i0, f0, t0), (i1, _f1, _t1) = trechos[0], trechos[1]
        gap = entrada.pergunta[f0:i1]
        if _RE_VERBO_AUTOS.match(t0.strip()) and _RE_AOS_AUTOS.match(gap):
            fundir_autos = True
            atualizados.add(0)
    return atualizados, fundir_autos


def _pos_sanear_trechos_v6(
    entrada: EntradaNLU, trechos: list[tuple[int, int, str]]
) -> list[tuple[int, int, str]]:
    """Aplica a convenção canônica de bordas v6 aos trechos previstos."""
    novos: list[tuple[int, int, str]] = []
    prev_fim = 0
    unico = len(trechos) == 1
    for ini, fim, txt in trechos:
        tr = Trecho(fonte="pergunta", inicio=ini, fim=fim, texto=txt)
        saneado = _sanear_regra_verbo(entrada, tr, prev_fim)
        if saneado == tr:
            saneado = _sanear_regra_ponte(entrada, tr)
        if saneado == tr and prev_fim == 0:
            saneado = _sanear_regra_preambulo(entrada, tr, prev_fim)
        if saneado == tr and unico and ini > 0 and entrada.pergunta[:ini].strip().lower() == "para":
            cand = normalizar_trecho(
                entrada, Trecho(fonte="pergunta", inicio=0, fim=fim, texto=entrada.pergunta[:fim])
            )
            if trecho_canonico(entrada, cand):
                saneado = cand
        if saneado.inicio >= prev_fim and saneado.fim <= len(entrada.pergunta):
            tr = saneado
        novos.append((tr.inicio, tr.fim, tr.texto))
        prev_fim = tr.fim
    return novos


_REGEX_PONTE_CATAFORICA = re.compile(
    r"^(?:e\s+)?(?:considerando|de posse|diante|tendo|frente|à luz)\b",
    re.IGNORECASE,
)


def _eh_span_ponte_curta(
    texto: str,
    *,
    usar_regex_ponte_curta: bool = True,
    permitir_ponte_cataforica: bool = True,
) -> bool:
    limpo = texto.strip()
    if not limpo:
        return False
    palavras = limpo.split()
    if len(palavras) == 1 and palavras[0].lower().strip(".,;:?!") in _CONECTIVOS_ISOLADOS:
        return True
    if not usar_regex_ponte_curta:
        return False
    if not permitir_ponte_cataforica and _REGEX_PONTE_CATAFORICA.match(limpo):
        return False
    return len(palavras) <= 6 and bool(_REGEX_PONTE_CURTA.match(limpo))


def _identificar_spans_ponte(
    trechos: list[tuple[int, int, str]],
    *,
    usar_regex_ponte_curta: bool = True,
    permitir_ponte_cataforica: bool = True,
) -> set[int]:
    if len(trechos) <= 1:
        return set()
    return {
        k
        for k, (_, _, texto) in enumerate(trechos[:-1])
        if _eh_span_ponte_curta(
            texto,
            usar_regex_ponte_curta=usar_regex_ponte_curta,
            permitir_ponte_cataforica=permitir_ponte_cataforica,
        )
    }


def _resolver_deps_sem_pontes(
    n: int,
    arestas: list[tuple[int, int]],
    drop: set[int],
) -> list[tuple[int, int]]:
    por_dep: dict[int, list[int]] = {i: [] for i in range(n)}
    for dep, pre in arestas:
        por_dep[dep].append(pre)

    def _alcancaveis(no: int, visitados: set[int]) -> set[int]:
        saida: set[int] = set()
        for pre in por_dep[no]:
            if pre in visitados:
                continue
            if pre in drop:
                saida.update(_alcancaveis(pre, visitados | {pre}))
            else:
                saida.add(pre)
        return saida

    mantidos = [i for i in range(n) if i not in drop]
    novo_indice = {orig: idx for idx, orig in enumerate(mantidos)}
    pares_brutos: dict[int, set[int]] = {orig: _alcancaveis(orig, {orig}) for orig in mantidos}
    for d in sorted(drop):
        destino = next((m for m in mantidos if m > d), None)
        if destino is not None:
            pares_brutos[destino].update(_alcancaveis(d, {d}))

    filtradas: list[tuple[int, int]] = []
    for dep_orig in mantidos:
        dep_novo = novo_indice[dep_orig]
        for pre_orig in sorted(pares_brutos[dep_orig]):
            if pre_orig != dep_orig and pre_orig in novo_indice:
                filtradas.append((dep_novo, novo_indice[pre_orig]))
    return filtradas


def _absorver_spans_ponte(
    trechos: list[tuple[int, int, str]],
    classes: list[int],
    arestas: list[tuple[int, int]],
    indices_ponte: set[int],
    *,
    decodificacao_dag: bool,
) -> tuple[list[tuple[int, int, str]], list[int], list[tuple[int, int]]]:
    if not indices_ponte or len(indices_ponte) >= len(trechos):
        return trechos, classes, arestas
    mantidos = [i for i in range(len(trechos)) if i not in indices_ponte]
    novas_arestas = _resolver_deps_sem_pontes(len(trechos), arestas, indices_ponte)
    if _tem_ciclo(len(mantidos), novas_arestas):
        if not decodificacao_dag:
            raise ValueError(MSG_CICLO)
        sem_ciclo: list[tuple[int, int]] = []
        for aresta in novas_arestas:
            if not _tem_ciclo(len(mantidos), sem_ciclo + [aresta]):
                sem_ciclo.append(aresta)
        novas_arestas = sem_ciclo
    return [trechos[i] for i in mantidos], [classes[i] for i in mantidos], novas_arestas


def _decodificar_decisoes(
    decisoes: np.ndarray | None,
    quantidade: int,
    limiares: LimiaresNLU,
    *,
    indices_ignorados: set[int],
    fallback_por_componente: bool,
    versao_contrato: str = "1.0.0",
    temperatura_decisao: float = 1.0,
) -> list[int]:
    temp = validar_temperatura_decisao(temperatura_decisao)
    rotulos_contrato = decisoes_para_versao(versao_contrato)
    if decisoes is None or decisoes.ndim != 2 or tuple(decisoes.shape) != (quantidade, len(rotulos_contrato)):
        raise ValueError(MSG_ESTRUTURA)
    probabilidades = _softmax_np(decisoes.astype(np.float64) / temp)
    if not np.isfinite(probabilidades).all():
        raise ValueError(MSG_DECISAO)
    max_probs = probabilidades.max(axis=-1)
    classes = probabilidades.argmax(axis=-1).tolist()
    mantidos = [i for i in range(quantidade) if i not in indices_ignorados]
    abaixo = [i for i in mantidos if float(max_probs[i].item()) < limiares.decisao]
    if not abaixo:
        return classes
    if not fallback_por_componente or len(abaixo) == len(mantidos):
        raise ValueError(MSG_DECISAO)
    indice_clarificar = rotulos_contrato.index("clarificar")
    for i in abaixo:
        classes[i] = indice_clarificar
    return classes


def _deve_checar_margem_aresta(
    dependente: int,
    *,
    decodificacao_dag: bool,
    classes_decisao: list[int] | None,
    indices_ignorados: set[int] | None,
) -> bool:
    if not decodificacao_dag:
        return True
    if indices_ignorados and dependente in indices_ignorados:
        return False
    if classes_decisao is not None:
        rotulos = decisoes_para_versao("2.0.0")
        permitidos = {rotulos.index("executar"), rotulos.index("documental")}
        if classes_decisao[dependente] not in permitidos:
            return False
    return True


def _decodificar_arestas_dag(
    probabilidades_dependencia: np.ndarray,
    limiares: LimiaresNLU,
    *,
    decodificacao_dag: bool,
    classes_decisao: list[int] | None = None,
    indices_ignorados: set[int] | None = None,
) -> list[tuple[int, int]]:
    quantidade = int(probabilidades_dependencia.shape[0])
    candidatas: list[tuple[float, int, int]] = []
    for dependente in range(quantidade):
        checar_margem = _deve_checar_margem_aresta(
            dependente,
            decodificacao_dag=decodificacao_dag,
            classes_decisao=classes_decisao,
            indices_ignorados=indices_ignorados,
        )
        for prerequisito in range(quantidade):
            if dependente == prerequisito:
                continue
            probabilidade = float(probabilidades_dependencia[dependente, prerequisito])
            if checar_margem and abs(probabilidade - limiares.dependencia) <= limiares.margem_dependencia:
                raise ValueError(MSG_DEPENDENCIA)
            if probabilidade > limiares.dependencia:
                candidatas.append((probabilidade, dependente, prerequisito))

    if not decodificacao_dag:
        arestas = [(dep, pre) for _, dep, pre in candidatas]
        if _tem_ciclo(quantidade, arestas):
            raise ValueError(MSG_CICLO)
        return arestas

    # Seleciona as arestas mais prováveis mantendo aciclicidade sem abortar por ciclo fraco.
    candidatas.sort(key=lambda item: (-item[0], item[1], item[2]))
    arestas_dag: list[tuple[int, int]] = []
    for _, dep, pre in candidatas:
        if not _tem_ciclo(quantidade, arestas_dag + [(dep, pre)]):
            arestas_dag.append((dep, pre))
    return arestas_dag


def _decodificar_arestas_dag_global(
    probabilidades_dependencia: np.ndarray,
    limiares: LimiaresNLU,
    *,
    classes_decisao: list[int] | None = None,
    indices_ignorados: set[int] | None = None,
) -> list[tuple[int, int]]:
    """Seleciona o DAG ótimo dentre os 1/3/25/543 possíveis até 4 componentes."""
    quantidade = int(probabilidades_dependencia.shape[0])
    if quantidade > 4:
        return _decodificar_arestas_dag(
            probabilidades_dependencia,
            limiares,
            decodificacao_dag=True,
            classes_decisao=classes_decisao,
            indices_ignorados=indices_ignorados,
        )
    melhor = _melhor_dag_global(probabilidades_dependencia, limiares.dependencia)
    for dep, pre in _pares_fronteira_dag(quantidade, melhor):
        if not _deve_checar_margem_aresta(
            dep,
            decodificacao_dag=True,
            classes_decisao=classes_decisao,
            indices_ignorados=indices_ignorados,
        ):
            continue
        probabilidade = float(probabilidades_dependencia[dep, pre].item())
        if abs(probabilidade - limiares.dependencia) <= limiares.margem_dependencia:
            raise ValueError(MSG_DEPENDENCIA)
    return list(melhor)


def _alcanca_indireto_dag(adj: dict[int, set[int]], origem: int, destino: int) -> bool:
    visitados: set[int] = set()
    fila = [v for v in adj[origem] if v != destino]
    while fila:
        atual = fila.pop()
        if atual == destino:
            return True
        if atual not in visitados:
            visitados.add(atual)
            fila.extend(adj[atual] - visitados)
    return False


def _recuperar_losangos_v6(
    u: int,
    n: int,
    adj: dict[int, set[int]],
    probs_dep: np.ndarray,
) -> None:
    for v in list(adj[u]):
        for w in list(adj[v]):
            if w in adj[u] or w >= u or float(probs_dep[u, w].item()) < 0.30:
                continue
            candidatas = [(x, y) for x in range(n) for y in adj[x]] + [(u, w)]
            if not _tem_ciclo(n, candidatas):
                adj[u].add(w)


def _refinar_arestas_transitivas_v6(
    trechos: list[tuple[int, int, str]],
    arestas: list[tuple[int, int]],
    probs_dep: np.ndarray,
    *,
    podar_transitivas: bool = True,
) -> list[tuple[int, int]]:
    """Remove atalhos transitivos sem pista léxica e recupera losangos de letalidade."""
    n = len(trechos)
    if n < 3 or probs_dep.shape[0] != n:
        return arestas
    adj: dict[int, set[int]] = {u: set() for u in range(n)}
    for dep, pre in arestas:
        adj[dep].add(pre)
    for u in range(n):
        texto_u = trechos[u][2]
        tem_pista_razao = bool(_RE_PISTA_DIAMANTE_RAZAO.search(texto_u))
        if podar_transitivas:
            for w in list(adj[u]):
                if (
                    _alcanca_indireto_dag(adj, u, w)
                    and not tem_pista_razao
                    and float(probs_dep[u, w].item()) < 0.88
                ):
                    adj[u].remove(w)
        if tem_pista_razao and _RE_DIAMANTE_LETALIDADE.search(texto_u):
            _recuperar_losangos_v6(u, n, adj, probs_dep)
    return sorted((u, v) for u in range(n) for v in adj[u])


def _aplicar_ponte_e_saneamento_v6(
    entrada: EntradaNLU,
    trechos: list[tuple[int, int, str]],
    classes: list[int],
    arestas: list[tuple[int, int]],
    probabilidades_dependencia: np.ndarray,
    *,
    indices_ponte: set[int],
    fundir_autos: bool,
    decodificacao_dag: bool,
    absorver_spans_ponte: bool,
    refinar_arestas_transitivas: bool = True,
    podar_transitivas_fracas: bool = True,
) -> tuple[list[tuple[int, int, str]], list[int], list[tuple[int, int]]]:
    """Aplica absorção de pontes, fusão de verbo 'aos autos', redução transitiva e saneamento de bordas."""
    quantidade = len(trechos)
    if indices_ponte:
        old_t0 = trechos[0]
        old_t1 = trechos[1] if len(trechos) >= 2 else None
        trechos, classes, arestas = _absorver_spans_ponte(
            trechos, classes, arestas, indices_ponte, decodificacao_dag=decodificacao_dag,
        )
        if fundir_autos and old_t1 is not None and len(trechos) < quantidade:
            trechos[0] = (old_t0[0], old_t1[1], entrada.pergunta[old_t0[0]:old_t1[1]])
    elif absorver_spans_ponte and decodificacao_dag and refinar_arestas_transitivas:
        arestas = _refinar_arestas_transitivas_v6(
            trechos, arestas, probabilidades_dependencia, podar_transitivas=podar_transitivas_fracas
        )
    if absorver_spans_ponte:
        trechos = _pos_sanear_trechos_v6(entrada, trechos)
    return trechos, classes, arestas


def decodificar(
    entrada: EntradaNLU,
    tokens: dict,
    saidas: dict,
    limiares: LimiaresNLU,
    *,
    decodificacao_dag: bool = False,
    decodificacao_global_dag: bool = False,
    absorver_spans_ponte: bool = False,
    fallback_por_componente: bool = False,
    versao_contrato: str = "1.0.0",
    temperatura_decisao: float = 1.0,
    usar_regex_ponte_curta: bool = True,
    permitir_ponte_cataforica: bool = True,
    refinar_arestas_transitivas: bool = True,
    podar_transitivas_fracas: bool = False,
) -> AnotacaoNLU:
    """Converte saídas do modelo em anotação ou esclarecimento conservador."""
    decisoes_contrato = decisoes_para_versao(versao_contrato)
    try:
        spans = extrair_spans(entrada, tokens, saidas.get("bio"), limiares)
    except ValueError as erro:
        return _clarificar(entrada, str(erro), versao_contrato)
    mapa = sorted((item for bloco in tokens["mapa_tokens"] for item in bloco if item is not None),
                  key=lambda item: item["global"])
    trechos = [(mapa[i]["inicio"], mapa[j - 1]["fim"],
                entrada.pergunta[mapa[i]["inicio"]:mapa[j - 1]["fim"]]) for i, j in spans]
    indices_ponte, fundir_autos = (
        _detectar_fragmentos_especiais_v6(
            entrada,
            trechos,
            _identificar_spans_ponte(
                trechos,
                usar_regex_ponte_curta=usar_regex_ponte_curta,
                permitir_ponte_cataforica=permitir_ponte_cataforica,
            ),
        )
        if absorver_spans_ponte
        else (set(), False)
    )

    try:
        classes = _decodificar_decisoes(
            _matriz(saidas.get("decisoes")),
            len(trechos),
            limiares,
            indices_ignorados=indices_ponte,
            fallback_por_componente=fallback_por_componente,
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
        if decodificacao_global_dag:
            arestas = _decodificar_arestas_dag_global(
                probabilidades_dependencia,
                limiares,
                classes_decisao=classes,
                indices_ignorados=indices_ponte,
            )
        else:
            arestas = _decodificar_arestas_dag(
                probabilidades_dependencia,
                limiares,
                decodificacao_dag=decodificacao_dag,
                classes_decisao=classes,
                indices_ignorados=indices_ponte,
            )
        trechos, classes, arestas = _aplicar_ponte_e_saneamento_v6(
            entrada,
            trechos,
            classes,
            arestas,
            probabilidades_dependencia,
            indices_ponte=indices_ponte,
            fundir_autos=fundir_autos,
            decodificacao_dag=(decodificacao_dag or decodificacao_global_dag),
            absorver_spans_ponte=absorver_spans_ponte,
            refinar_arestas_transitivas=refinar_arestas_transitivas,
            podar_transitivas_fracas=podar_transitivas_fracas,
        )
    except ValueError as erro:
        return _clarificar(entrada, str(erro), versao_contrato)

    componentes = []
    for indice, (char_inicio, char_fim, texto) in enumerate(trechos):
        depende_de = [
            f"c{prerequisito}"
            for dependente, prerequisito in sorted(arestas)
            if dependente == indice
        ]
        componentes.append(ComponenteNLU(
            id=f"c{indice}",
            trecho=Trecho(
                fonte="pergunta", inicio=char_inicio, fim=char_fim, texto=texto,
            ),
            decisao=decisoes_contrato[classes[indice]],
            depende_de=depende_de,
        ))

    return AnotacaoNLU(
        versao=versao_contrato, id="predicao", familia_id="nao_atribuida",
        entrada=entrada, componentes=componentes, esclarecimento=None,
    )


def para_pedido_misto(previsao: AnotacaoNLU) -> PedidoMisto:
    if not isinstance(previsao, AnotacaoNLU):
        raise ValueError("previsão deve ser AnotacaoNLU")
    previsao = validar_anotacao(previsao)
    if any(c.decisao == "documental" for c in previsao.componentes):
        raise ValueError("PedidoMisto histórico não suporta decisão documental")
    return PedidoMisto(
        texto=previsao.entrada.pergunta,
        componentes=[
            Componente(
                id=componente.id,
                texto=componente.trecho.texto,
                decisao=componente.decisao,
                justificativa=JUSTIFICATIVAS[componente.decisao],
                depende_de=list(componente.depende_de),
            )
            for componente in previsao.componentes
        ],
        esclarecimento_decomposicao=previsao.esclarecimento,
    )
