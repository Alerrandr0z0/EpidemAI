"""Gramática bounded de parâmetros: consumo contíguo, sem classificação densa.

Intervalos referem-se ao texto normalizado. Reconhecer uma palavra não autoriza
consumir seus vizinhos: cada produção avança o cursor sobre uma cláusula inteira.
Não há fallback para o extrator legado nem remoção global de palavras neutras.
"""
from __future__ import annotations

import datetime as dt
import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Any

from .campos_ativos import Filtros, Periodo
from .extrasor_slots import normalizar_texto
from .vocabulario import (
    DimensaoID, MetricaID, OFFICIAL_BAIRROS, Ordenacao, SUB_BAIRRO_TO_BAIRRO_MAP,
)


@dataclass(frozen=True)
class Reconhecimento:
    campo: str
    valor: Any
    inicio: int
    fim: int


@dataclass
class ParametrosLexicais:
    metrica: MetricaID | None = None
    filtros: Filtros = field(default_factory=Filtros)
    dimensoes: list[DimensaoID] = field(default_factory=list)
    ordenacao: Ordenacao | None = None
    limite: int | None = None
    limpar_tempo: bool = False
    consumidos: list[Reconhecimento] = field(default_factory=list)
    dominios_nao_suportados: list[str] = field(default_factory=list)
    sobras: list[str] = field(default_factory=list)
    erro: str | None = None


_METRICAS = (
    (r"(?:taxa|proporcao|percentual|porcentagem) de internados que precisaram de uti", MetricaID.TAXA_UTI_HOSPITALIZADOS),
    (r"(?:taxa|proporcao|percentual|porcentagem) de (?:pacientes )?(?:uti entre (?:os )?(?:pacientes )?hospitalizados|hospitalizados por srag que precisaram de uti|(?:pacientes )?hospitalizados que precisaram de uti)", MetricaID.TAXA_UTI_HOSPITALIZADOS),
    (r"(?:taxa de )?letalidade(?: (?:geral|oficial|acumulada)(?: atual)?)?", MetricaID.LETALIDADE_ENCERRADOS),
    (r"(?:taxa|proporcao|percentual|porcentagem) de (?:obitos|mortes) (?:entre|sobre) (?:os )?casos encerrados", MetricaID.LETALIDADE_ENCERRADOS),
    (r"pacientes (?:foram )?internados em uti|internacoes em uti|uti", MetricaID.INTERNACOES_UTI),
    (r"(?:(?:pessoas|pacientes) )?foram parar na uti|pacientes graves precisaram de terapia intensiva|pessoas ficaram internadas na uti", MetricaID.INTERNACOES_UTI),
    (r"pacientes (?:precisaram de|necessitaram de) (?:hospitalizacao|internacao)|hospitalizacoes|internacoes|hospitalizados", MetricaID.HOSPITALIZACOES_TOTAIS),
    (r"(?:pessoas|pacientes) foram hospitalizad[oa]s", MetricaID.HOSPITALIZACOES_TOTAIS),
    (r"pacientes (?:necessitaram de|precisaram de) suporte ventilatorio|suporte ventilatorio|ventilacao|respirador|intubados", MetricaID.SUPORTE_VENTILATORIO),
    (r"(?:(?:pessoas|pacientes) )?(?:foram )?(?:intubad[oa]s|entubad[oa]s)|precisaram usar respirador|pacientes ficaram no ventilador", MetricaID.SUPORTE_VENTILATORIO),
    (r"(?:(?:pessoas|pacientes) )?(?:morreram|faleceram|perderam a vida)|vitimas fatais|falecimentos|obitos|mortes", MetricaID.OBITOS_TOTAIS),
    (r"casos confirmados", MetricaID.CASOS_CONFIRMADOS),
    (r"casos(?: notificados)?|notificacoes", MetricaID.CASOS_NOTIFICADOS),
)
_BAIRROS = sorted(set(OFFICIAL_BAIRROS) | set(SUB_BAIRRO_TO_BAIRRO_MAP), key=len, reverse=True)
_DIMENSOES = {
    "sexo": DimensaoID.SEXO, "genero": DimensaoID.SEXO,
    "bairro": DimensaoID.BAIRRO, "bairros": DimensaoID.BAIRRO,
    "ano": DimensaoID.ANO_EPI, "zona": DimensaoID.ZONA,
}


def _normalizar(texto: str) -> str:
    # O hífen de COVID-19 é parte do nome; sinal negativo de idade não é
    # pontuação descartável. Faixas numéricas explícitas mantêm seu operador.
    texto = re.sub(r"covid[- ]19", "covid", texto, flags=re.I)
    texto = re.sub(r"(?<=\d)-(?=\d)", " a ", texto)
    texto = re.sub(r"(?<!\d)-\s*(?=\d)", " negativo ", texto)
    texto = "".join(c for c in unicodedata.normalize("NFD", texto)
                    if unicodedata.category(c) != "Mn").lower()
    # Apenas pontuação frasal é neutra. Operadores (+, >, =, etc.) permanecem
    # no fluxo léxico e exigiriam produção própria; nunca viram igualdade.
    return " ".join(re.sub(r"[?!,.;:()]", " ", texto).split())


def parametrizar_span(texto: str, *, permitir_elipse: bool = False) -> ParametrosLexicais:
    """Analisa uma cabeça e uma sequência de cláusulas completas conhecidas."""
    t = _normalizar(texto)
    p = ParametrosLexicais()
    pos = 0
    vistos: set[str] = set()

    def reconhecer(padrao: str, campo: str, valor: Any = None):
        nonlocal pos
        m = re.match(rf"(?:{padrao})(?= |$)", t[pos:])
        if not m:
            return None
        fim = pos + m.end()
        p.consumidos.append(Reconhecimento(campo, valor, pos, fim))
        pos = fim + (fim < len(t))
        return m

    def unico(campo: str) -> bool:
        if campo in vistos:
            p.erro = "restricao_ambigua"
            return False
        vistos.add(campo)
        return True

    def dimensao(dim: DimensaoID) -> None:
        if p.dimensoes:
            p.erro = "multiplas_dimensoes_nao_implementadas"
        else:
            p.dimensoes = [dim]
            p.ordenacao = Ordenacao(campo="ano_epi" if dim == DimensaoID.ANO_EPI else "valor",
                                    direcao="asc" if dim == DimensaoID.ANO_EPI else "desc")

    # Domínios são diagnósticos, não mecanismo de aceitação da gramática.
    for dominio, padrao in {
        "vacina": r"vacin\w*|imuniz\w*",
        "comorbidade": r"diabet\w*|hipertens\w*|cardiopat\w*|comorbidad\w*|gestant\w*|obes\w*",
        "outro_agravo": r"dengue|zika|chikungunya",
        "raca_etnia": r"raca|etnia|cor",
        "ocupacao": r"ocupacao|profissao|medicos?|enfermeir[oa]s?",
        "unidade_micro": r"ubs|cep|posto de saude|unidade basica",
    }.items():
        if re.search(rf"\b(?:{padrao})\b", t):
            p.dominios_nao_suportados.append(dominio)
    if p.dominios_nao_suportados:
        p.erro = "criterios_nao_atendidos"
        return p

    reconhecer(r"e|tambem me diga", "cabeca")
    reconhecer(r"me mostra|quero saber", "cabeca_pedido")
    if (m := reconhecer(r"em (202[0-6])(?= quantos| quantas)", "ano_anteposto")):
        p.filtros.anos_epi = [int(m.group(1))]
        vistos.add("tempo")
    reconhecer(r"quantos|quantas|qtos|qnts|qual(?: e| foi)?(?: o| a)?|quais(?: sao)?(?: os| as)?|mostre", "cabeca")
    reconhecer(r"o total de|total de|numero total de|numero de", "cabeca_contagem")
    agente = reconhecer(r"(principal )?agentes? etiologicos?", "dimensao", DimensaoID.CLASSI_FIN)
    if agente:
        p.metrica = MetricaID.CASOS_NOTIFICADOS
        dimensao(DimensaoID.CLASSI_FIN)
        p.limite = 1 if agente.group(1) else None
    ranking = reconhecer(r"(?:os )?(\d{1,2}) bairros com mais|top (\d{1,2}) bairros(?: com mais)?", "ranking")
    if ranking:
        p.limite = int(next(g for g in ranking.groups() if g is not None))
        dimensao(DimensaoID.BAIRRO)
    elif reconhecer(r"ranking de bairros(?: com mais)?", "ranking", 5):
        p.limite = 5
        dimensao(DimensaoID.BAIRRO)

    if permitir_elipse and reconhecer(r"(?:em )?todos os anos(?: nao ha nenhum caso)?", "limpar_tempo"):
        p.limpar_tempo = True
    else:
        m = reconhecer(r"distribuicao anual de|serie anual de|serie historica de", "dimensao", DimensaoID.ANO_EPI)
        if m:
            dimensao(DimensaoID.ANO_EPI)
        else:
            reconhecer(r"distribuicao(?: de)?", "cabeca_distribuicao")
        for padrao, metrica in _METRICAS:
            if reconhecer(padrao, "metrica", metrica):
                p.metrica = metrica
                break

    # Os modificadores de evento pertencem à cabeça, não são fillers móveis.
    if p.metrica == MetricaID.CASOS_NOTIFICADOS:
        reconhecer(r"de srag", "agravo", "SRAG")
        m = reconhecer(r"de (covid|influenza|gripe)", "etiologia")
        if m:
            p.filtros.classi_fin = [5 if m.group(1) == "covid" else 1]
            vistos.add("etiologia")
        if reconhecer(r"foram confirmados", "metrica", MetricaID.CASOS_CONFIRMADOS):
            p.metrica = MetricaID.CASOS_CONFIRMADOS
        else:
            reconhecer(r"foram notificados|notificados", "evento_notificacao")
    if p.metrica:
        reconhecer(r"ocorreram|houve|tivemos", "evento")

    while pos < len(t) and p.erro is None:
        inicio = pos
        # Agravo, território e etiologia: cláusulas completas, uma ocorrência.
        if reconhecer(r"(?:de|por|com) srag", "agravo", "SRAG"):
            if not unico("agravo"):
                break
        elif p.metrica in {
            MetricaID.CASOS_NOTIFICADOS, MetricaID.CASOS_CONFIRMADOS, MetricaID.OBITOS_TOTAIS,
        } and reconhecer(r"foram registrados|registrados", "evento_registro"):
            if not unico("evento_registro"):
                break
        elif p.metrica and reconhecer(r"tivemos", "evento"):
            if not unico("evento"):
                break
        elif reconhecer(r"em mossoro|no municipio de mossoro", "territorio", "Mossoró"):
            if not unico("territorio"):
                break
        elif (m := reconhecer(r"(?:de|da|por) (covid|influenza|gripe)", "etiologia")):
            if not unico("etiologia"):
                break
            p.filtros.classi_fin = [5 if m.group(1) == "covid" else 1]
        elif (m := reconhecer(r"(?:no |em )?(?:primeiro|1|1o) semestre de (202[0-6])", "periodo")):
            if not unico("tempo"):
                break
            ano = int(m.group(1))
            p.filtros.periodo = Periodo(de=dt.date(ano, 1, 1), ate=dt.date(ano, 6, 30), base="sintomas")
        elif (m := reconhecer(r"(?:em|no ano de|de) (202[0-6])", "ano")):
            if not unico("tempo"):
                break
            p.filtros.anos_epi = [int(m.group(1))]
        elif (m := reconhecer(r"(?:entre a |na |de )?faixa(?: etaria)? (\d{1,3}) (?:a|e|ate) (\d{1,3})(?: anos)?|entre (\d{1,3}) e (\d{1,3}) anos|de (\d{1,3}) a (\d{1,3}) anos", "idade_intervalo")):
            if not unico("idade"):
                break
            valores = [int(g) for g in m.groups() if g is not None]
            if not 0 <= valores[0] <= valores[1] <= 120:
                p.erro = "idade_invalida"
                break
            p.filtros.idade_min, p.filtros.idade_max = valores
        elif reconhecer(r"(?:em |entre )?(?:criancas )?menores? de 2 anos|bebes|lactentes", "faixa", "menor_2"):
            if not unico("idade"):
                break
            p.filtros.faixa_etaria = "menor_2"
        elif reconhecer(r"idosos|idosas|60 anos ou mais", "faixa", "idoso_60_mais"):
            if not unico("idade"):
                break
            p.filtros.faixa_etaria = "idoso_60_mais"
        elif (m := reconhecer(r"(?:com|de|idade de) (\d{1,3}) anos", "idade_exata")):
            if not unico("idade"):
                break
            idade = int(m.group(1))
            if idade > 120:
                p.erro = "idade_invalida"
                break
            p.filtros.idade_anos = idade
        elif (m := reconhecer(r"(?:(?:de|dos|das|entre|em) )?(homem|homens|mulher|mulheres|masculino|feminino)", "sexo")):
            if not unico("sexo"):
                break
            p.filtros.sexo = "M" if m.group(1) in ("homem", "homens", "masculino") else "F"
        elif (m := reconhecer(r"por (sexo|genero|bairro|bairros|ano|zona)", "dimensao")):
            dimensao(_DIMENSOES[m.group(1)])
        elif reconhecer(r"entre zona urbana e zona rural", "dimensao", DimensaoID.ZONA):
            dimensao(DimensaoID.ZONA)
        elif reconhecer(r"por agente etiologico|por classificacao final", "dimensao", DimensaoID.CLASSI_FIN):
            dimensao(DimensaoID.CLASSI_FIN)
        elif p.metrica == MetricaID.LETALIDADE_ENCERRADOS and reconhecer(
            r"entre (?:os )?casos encerrados", "denominador", "encerrados"
        ):
            if not unico("denominador"):
                break
        elif p.metrica == MetricaID.LETALIDADE_ENCERRADOS and (m := reconhecer(
            r"(?:entre (?:os )?(?:pacientes |casos )?(?:com srag )?|em )(internados em uti|uti|hospitalizados|internados|ventilacao)",
            "gravidade",
        )):
            if not unico("gravidade"):
                break
            p.filtros.gravidade = ["uti" if "uti" in m.group(1) else
                                   "ventilacao" if m.group(1) == "ventilacao" else "internacao"]
        elif p.metrica and reconhecer(r"ao todo$|no total$", "fecho_total"):
            pass
        else:
            for bairro in _BAIRROS:
                if reconhecer(rf"(?:no |na |em )?(?:bairro )?{re.escape(normalizar_texto(bairro))}", "bairro", bairro):
                    if unico("bairro"):
                        p.filtros.bairros = [SUB_BAIRRO_TO_BAIRRO_MAP.get(bairro, bairro)]
                    break
            if pos == inicio:
                p.erro = "termos_nao_resolvidos"
        # Dimensão isolada é uma contagem explicitamente solicitada.
        if p.metrica is None and p.dimensoes:
            p.metrica = MetricaID.CASOS_NOTIFICADOS

    if pos < len(t):
        p.sobras = [t[pos:]]
    if p.dimensoes == [DimensaoID.ANO_EPI] and not (p.filtros.anos_epi or p.filtros.periodo):
        p.erro = p.erro or "periodo_obrigatorio"
    if p.metrica is None and not permitir_elipse:
        p.erro = p.erro or "metrica_obrigatoria"
    if not t or (permitir_elipse and p.metrica is None and not p.consumidos):
        p.erro = p.erro or "consulta_invalida"
    if permitir_elipse and not (
        p.metrica or p.dimensoes or p.limpar_tempo
        or any(r.campo in {"idade_intervalo", "idade_exata", "faixa", "sexo",
                          "bairro", "ano", "periodo", "etiologia"} for r in p.consumidos)
    ):
        p.erro = p.erro or "consulta_invalida"
    valores = {
        "sexo": p.filtros.sexo, "bairro": p.filtros.bairros,
        "ano": p.filtros.anos_epi, "ano_anteposto": p.filtros.anos_epi,
        "periodo": p.filtros.periodo,
        "idade_exata": p.filtros.idade_anos,
        "idade_intervalo": (p.filtros.idade_min, p.filtros.idade_max),
        "etiologia": p.filtros.classi_fin, "gravidade": p.filtros.gravidade,
        "dimensao": p.dimensoes, "ranking": p.limite,
    }
    p.consumidos = [
        replace(r, valor=valores[r.campo]) if r.campo in valores else r
        for r in p.consumidos
    ]
    return p


def identificar_metrica(texto: str) -> MetricaID | None:
    """Somente a métrica de uma produção integralmente reconhecida."""
    p = parametrizar_span(texto, permitir_elipse=True)
    return p.metrica if p.erro is None else None
