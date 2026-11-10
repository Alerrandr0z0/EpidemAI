"""Decodificação conservadora de BIO, decisões e dependências.

Qualquer sinal insuficiente vira esclarecimento global nesta primeira versão.
Nenhum resultado externo, SQL ou autorização é criado aqui.
"""

from __future__ import annotations

import math

import torch
from pydantic import field_validator

from .contrato_nlu_unificado import DECISOES, AnotacaoNLU, ComponenteNLU, EntradaNLU, Fechado, Trecho
from .pedidos_mistos import Componente, PedidoMisto
from .grafos_nlu import ordenar_dependencias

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


def _clarificar(entrada: EntradaNLU, mensagem: str) -> AnotacaoNLU:
    return AnotacaoNLU(
        versao="1.0.0", id="predicao", familia_id="nao_atribuida",
        entrada=entrada, componentes=[], esclarecimento=mensagem,
    )


def _matriz(tensor) -> torch.Tensor | None:
    if not isinstance(tensor, torch.Tensor):
        return None
    return tensor.detach().to("cpu")


def _tem_ciclo(quantidade: int, arestas: list[tuple[int, int]]) -> bool:
    adjacentes: dict[int, list[int]] = {i: [] for i in range(quantidade)}
    for origem, destino in arestas:
        adjacentes[origem].append(destino)

    try:
        ordenar_dependencias(adjacentes)
        return False
    except ValueError:
        return True


def extrair_spans(entrada: EntradaNLU, tokens: dict, bio, limiares: LimiaresNLU) -> list[tuple[int, int]]:
    """Valida BIO sem reparação; retorna índices globais de tokens ou erro."""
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

    bio = _matriz(bio)
    if bio is None or bio.ndim != 2 or tuple(bio.shape) != (len(mapa), 3):
        raise ValueError(MSG_ESTRUTURA)

    probabilidades_bio = torch.softmax(bio, dim=-1)
    if not torch.isfinite(probabilidades_bio).all():
        raise ValueError(MSG_ESTRUTURA)
    if float(probabilidades_bio.max(dim=-1).values.min()) < limiares.bio:
        raise ValueError(MSG_ESTRUTURA)

    rotulos = probabilidades_bio.argmax(dim=-1).tolist()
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
        else:
            if inicio is not None:
                spans.append((inicio, posicao))
                inicio = None
    if inicio is not None:
        spans.append((inicio, len(rotulos)))

    if not spans:
        raise ValueError(MSG_VAZIO)

    trechos: list[tuple[int, int, str]] = []
    for comeco, fim in spans:
        itens = mapa[comeco:fim]
        if any(item["fonte"] != "pergunta" for item in itens):
            raise ValueError(MSG_ESTRUTURA)
        char_inicio = itens[0]["inicio"]
        char_fim = itens[-1]["fim"]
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


def decodificar(
    entrada: EntradaNLU, tokens: dict, saidas: dict, limiares: LimiaresNLU,
) -> AnotacaoNLU:
    """Converte saídas do modelo em anotação ou esclarecimento conservador."""
    try:
        spans = extrair_spans(entrada, tokens, saidas.get("bio"), limiares)
    except ValueError as erro:
        return _clarificar(entrada, str(erro))
    mapa = sorted((item for bloco in tokens["mapa_tokens"] for item in bloco if item is not None),
                  key=lambda item: item["global"])
    trechos = [(mapa[i]["inicio"], mapa[j - 1]["fim"],
                entrada.pergunta[mapa[i]["inicio"]:mapa[j - 1]["fim"]]) for i, j in spans]
    ordenados = trechos

    decisoes = _matriz(saidas.get("decisoes"))
    if decisoes is None or decisoes.ndim != 2 or tuple(decisoes.shape) != (len(trechos), 4):
        return _clarificar(entrada, MSG_ESTRUTURA)
    probabilidades_decisao = torch.softmax(decisoes, dim=-1)
    if not torch.isfinite(probabilidades_decisao).all():
        return _clarificar(entrada, MSG_DECISAO)
    if float(probabilidades_decisao.max(dim=-1).values.min()) < limiares.decisao:
        return _clarificar(entrada, MSG_DECISAO)
    classes = probabilidades_decisao.argmax(dim=-1).tolist()

    dependencias = _matriz(saidas.get("dependencias"))
    quantidade = len(trechos)
    if dependencias is None or dependencias.ndim != 2 or tuple(dependencias.shape) != (quantidade, quantidade):
        return _clarificar(entrada, MSG_ESTRUTURA)
    probabilidades_dependencia = torch.sigmoid(dependencias)
    if not torch.isfinite(probabilidades_dependencia).all():
        return _clarificar(entrada, MSG_DEPENDENCIA)

    arestas: list[tuple[int, int]] = []
    for dependente in range(quantidade):
        for prerequisito in range(quantidade):
            if dependente == prerequisito:
                continue
            probabilidade = float(probabilidades_dependencia[dependente, prerequisito])
            if abs(probabilidade - limiares.dependencia) <= limiares.margem_dependencia:
                return _clarificar(entrada, MSG_DEPENDENCIA)
            if probabilidade > limiares.dependencia:
                arestas.append((dependente, prerequisito))

    if _tem_ciclo(quantidade, arestas):
        return _clarificar(entrada, MSG_CICLO)

    componentes = []
    for indice, (char_inicio, char_fim, texto) in enumerate(ordenados):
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
            decisao=DECISOES[classes[indice]],
            depende_de=depende_de,
        ))

    return AnotacaoNLU(
        versao="1.0.0", id="predicao", familia_id="nao_atribuida",
        entrada=entrada, componentes=componentes, esclarecimento=None,
    )


def para_pedido_misto(previsao: AnotacaoNLU) -> PedidoMisto:
    if not isinstance(previsao, AnotacaoNLU):
        raise ValueError("previsão deve ser AnotacaoNLU")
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
