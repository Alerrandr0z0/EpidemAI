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


def _decodificar_bio_viterbi(log_probs: torch.Tensor) -> list[int]:
    """Decodifica sequência BIO respeitando transições válidas via Viterbi."""
    comprimento = log_probs.shape[0]
    if comprimento == 0:
        return []
    penalidade = -1e9
    viterbi = torch.empty((comprimento, 3), dtype=log_probs.dtype, device=log_probs.device)
    backpointers = torch.zeros((comprimento, 3), dtype=torch.long, device=log_probs.device)

    mascara_inicio = torch.tensor([0.0, 0.0, penalidade], dtype=log_probs.dtype, device=log_probs.device)
    viterbi[0] = log_probs[0] + mascara_inicio

    transicao = torch.zeros((3, 3), dtype=log_probs.dtype, device=log_probs.device)
    transicao[0, 2] = penalidade

    for t in range(1, comprimento):
        scores = viterbi[t - 1].unsqueeze(1) + transicao + log_probs[t].unsqueeze(0)
        viterbi[t], backpointers[t] = scores.max(dim=0)

    caminho = [int(viterbi[-1].argmax().item())]
    for t in range(comprimento - 1, 0, -1):
        caminho.append(int(backpointers[t, caminho[-1]].item()))
    caminho.reverse()
    return caminho


def extrair_spans(entrada: EntradaNLU, tokens: dict, bio, limiares: LimiaresNLU) -> list[tuple[int, int]]:
    """Valida BIO via Viterbi restrito; retorna índices globais de tokens ou erro."""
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
    if not torch.isfinite(bio).all():
        raise ValueError(MSG_ESTRUTURA)

    indices_historico = [i for i, item in enumerate(mapa) if item["fonte"] != "pergunta"]
    indices_pergunta = [i for i, item in enumerate(mapa) if item["fonte"] == "pergunta"]
    if not indices_pergunta:
        raise ValueError(MSG_ESTRUTURA)
    if indices_pergunta != list(range(indices_pergunta[0], indices_pergunta[-1] + 1)):
        raise ValueError(MSG_ESTRUTURA)

    if indices_historico and indices_pergunta[0] > 0:
        bio = bio.clone()
        for idx_hist in indices_historico:
            bio[idx_hist] = torch.tensor([10.0, -10.0, -10.0], dtype=bio.dtype, device=bio.device)
        p0 = indices_pergunta[0]
        if not torch.allclose(bio[p0], bio[p0, :1].expand(3)):
            bio[p0, 1] = torch.logsumexp(bio[p0, 1:], dim=-1)
            bio[p0, 2] = -10.0

    probabilidades_bio = torch.softmax(bio, dim=-1)
    if not torch.isfinite(probabilidades_bio).all():
        raise ValueError(MSG_ESTRUTURA)

    for idx_hist in indices_historico:
        if (
            int(probabilidades_bio[idx_hist].argmax().item()) in (1, 2)
            and float(probabilidades_bio[idx_hist].max().item()) >= limiares.bio
        ):
            raise ValueError(MSG_ESTRUTURA)

    rotulos_pergunta = _decodificar_bio_viterbi(torch.log_softmax(bio[indices_pergunta], dim=-1))
    probs_caminho = [
        float(probabilidades_bio[idx_global, rotulo].item())
        for idx_global, rotulo in zip(indices_pergunta, rotulos_pergunta, strict=True)
    ]
    if (sum(probs_caminho) / len(probs_caminho)) < limiares.bio:
        raise ValueError(MSG_ESTRUTURA)

    rotulos = [0] * len(mapa)
    for idx_global, rotulo in zip(indices_pergunta, rotulos_pergunta, strict=True):
        rotulos[idx_global] = rotulo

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

    for comeco, fim in spans:
        probs_span = [
            float(probabilidades_bio[pos, rotulos[pos]].item())
            for pos in range(comeco, fim)
        ]
        if min(probs_span) < max(limiares.bio * 0.5, 1e-6):
            raise ValueError(MSG_ESTRUTURA)
        confianca_span = sum(probs_span) / (fim - comeco)
        if confianca_span < limiares.bio:
            raise ValueError(MSG_ESTRUTURA)

    spans_normalizados: list[tuple[int, int]] = []
    for comeco, fim in spans:
        while (
            comeco > 0
            and mapa[comeco - 1]["fonte"] == "pergunta"
            and mapa[comeco - 1]["fim"] == mapa[comeco]["inicio"]
            and mapa[comeco - 1]["texto"][-1:].isalnum()
            and mapa[comeco]["texto"][:1].isalnum()
        ):
            comeco -= 1
        while (
            fim < len(mapa)
            and mapa[fim]["fonte"] == "pergunta"
            and mapa[fim - 1]["fim"] == mapa[fim]["inicio"]
            and mapa[fim - 1]["texto"][-1:].isalnum()
            and mapa[fim]["texto"][:1].isalnum()
        ):
            fim += 1
        while comeco < fim and not mapa[comeco]["texto"].strip(".,;:?! \t\n"):
            comeco += 1
        while fim > comeco and not mapa[fim - 1]["texto"].strip(".,;:?! \t\n"):
            fim -= 1
        if comeco < fim:
            spans_normalizados.append((comeco, fim))
    spans = spans_normalizados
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


def calcular_confianca_saidas(saidas: dict, spans: list[tuple[int, int]]) -> float:
    """Escore mínimo de confiança ∈ [0, 1] entre BIO dos spans, decisões e arestas."""
    if not isinstance(saidas, dict) or not spans:
        return 0.0
    bio = _matriz(saidas.get("bio"))
    decisoes = _matriz(saidas.get("decisoes"))
    dependencias = _matriz(saidas.get("dependencias"))
    if bio is None or decisoes is None or dependencias is None:
        return 0.0
    if not (torch.isfinite(bio).all() and torch.isfinite(decisoes).all() and torch.isfinite(dependencias).all()):
        return 0.0
    if decisoes.shape[0] != len(spans) or tuple(dependencias.shape) != (len(spans), len(spans)):
        return 0.0

    probs_bio = torch.softmax(bio, dim=-1).max(dim=-1).values
    min_bio = min(float(probs_bio[inicio:fim].min().item()) for inicio, fim in spans if 0 <= inicio < fim <= probs_bio.shape[0])
    min_dec = float(torch.softmax(decisoes, dim=-1).max(dim=-1).values.min().item())
    if len(spans) > 1:
        probs_dep = torch.sigmoid(dependencias)
        off = probs_dep[~torch.eye(len(spans), dtype=torch.bool)]
        min_edge = float((off - 0.5).abs().min().item()) * 2.0
    else:
        min_edge = 1.0
    return max(0.0, min(1.0, min(min_bio, min_dec, min_edge)))


def _decodificar_arestas_dag(
    probabilidades_dependencia: torch.Tensor,
    limiares: LimiaresNLU,
    *,
    decodificacao_dag: bool,
) -> list[tuple[int, int]]:
    quantidade = int(probabilidades_dependencia.shape[0])
    candidatas: list[tuple[float, int, int]] = []
    for dependente in range(quantidade):
        for prerequisito in range(quantidade):
            if dependente == prerequisito:
                continue
            probabilidade = float(probabilidades_dependencia[dependente, prerequisito])
            if abs(probabilidade - limiares.dependencia) <= limiares.margem_dependencia:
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


def decodificar(
    entrada: EntradaNLU,
    tokens: dict,
    saidas: dict,
    limiares: LimiaresNLU,
    *,
    decodificacao_dag: bool = False,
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

    try:
        arestas = _decodificar_arestas_dag(
            probabilidades_dependencia, limiares, decodificacao_dag=decodificacao_dag,
        )
    except ValueError as erro:
        return _clarificar(entrada, str(erro))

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
