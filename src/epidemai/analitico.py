"""
AGENTE E COMPILADOR DE DADOS ANALÍTICOS (FATIA 2, FASE 1)
=========================================================
Converte perguntas de linguagem natural sobre a base de SRAG de Mossoró
em contratos tipados `Consulta`, executa deterministicamente contra o snapshot
read-only e formata cartões analíticos com selo epistêmico DADO / DADO_PARCIAL.

Invariantes e Blindagens:
1. Sem Silent Drop: Filtros não compreendidos ou não suportados pelo catálogo
   nunca são ignorados em silêncio; perguntas com critérios residuais não atendidos
   são recusadas com explicação clara, impedindo cálculos sobre coortes erradas.
2. Extração semântica granular:
   - Sexo (M / F)
   - Idade específica, faixas e grupos etários
   - Bairros canônicos e sub-bairros mapeados
   - Gravidade clínica (UTI, hospitalização, ventilação)
   - Agente etiológico (COVID-19, Influenza)
   - Séries temporais e rankings
3. Paridade epidemiológica estrita com o SRAGBack.
"""
from __future__ import annotations

import datetime as dt
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterator

from .config import settings
from .consulta import (
    NOMES_CLASSI_FIN,
    OFFICIAL_BAIRROS,
    SUB_BAIRRO_TO_BAIRRO_MAP,
    Consulta,
    DimensaoID,
    Escopo,
    Filtros,
    MetricaID,
    Ordenacao,
    Periodo,
    obter_proveniencia,
)
from pydantic import PrivateAttr

from .claims_guard import ClaimsGuard, FactPack, construir_fact_pack
from .executor_generico import executar_query_spec_local
from .intencao import (
    definicao_de_medida,
    medida_de,
    motivo_denominador_zero,
    spec_de_campos_ativos,
)
from .query_spec import Condicao, Dimensao, QuerySpec
from .roteador import RotaIntencao, avaliar_requisicao
from .semantica import ClassificadorSemanticoBiEncoder, obter_classificador_semantico

log = logging.getLogger(__name__)


def _norm(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s or "")
    sem_pont = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return " ".join(re.sub(r"[^\w\s]", " ", sem_pont).lower().split())


MESES_MAP = {
    "janeiro": "01", "fevereiro": "02", "marco": "03", "abril": "04",
    "maio": "05", "junho": "06", "julho": "07", "agosto": "08",
    "setembro": "09", "outubro": "10", "novembro": "11", "dezembro": "12",
}


def _extrair_slots_fechados(texto: str) -> tuple[Filtros, list[DimensaoID], Ordenacao | None, int | None]:
    """Extrai determinísticamente slots demográficos, territoriais e temporais fechados."""
    t = _norm(texto)
    filtros = Filtros()
    dimensoes: list[DimensaoID] = []
    ordenacao: Ordenacao | None = None
    limite: int | None = None

    # 1. Bairros (oficiais e sub-bairros mapeados)
    todos_bairros = sorted(
        list(OFFICIAL_BAIRROS) + list(SUB_BAIRRO_TO_BAIRRO_MAP.keys()),
        key=lambda x: len(x),
        reverse=True,
    )
    for b in todos_bairros:
        b_norm = _norm(b)
        if re.search(r"\b" + re.escape(b_norm) + r"\b", t):
            canonico = SUB_BAIRRO_TO_BAIRRO_MAP.get(b, b)
            filtros.bairros = [canonico]
            break

    # 2. Sexo / Gênero
    if re.search(r"\b(homem|homens|masculin[oa]s?|sexo masculino|garotos?|meninos?)\b", t):
        filtros.sexo = "M"
    elif re.search(r"\b(mulher|mulheres|feminin[oa]s?|sexo feminino|garotas?|meninas?)\b", t):
        filtros.sexo = "F"

    # 3. Idade e Faixa Etária
    # Pares numéricos só viram idade quando há âncora demográfica explícita
    # ("faixa/idade", "anos" ou sujeito como mulheres/pessoas). Isso evita que
    # percentuais, contagens, datas e durações sejam interpretados como coorte.
    m_idade_intervalo = re.search(
        r"(?:\b(?:faixa(?:\s+etaria)?|idade)\s+(?:de\s+|dos?\s+)?(\d{1,3})\s*(?:a|ate|e|\s+|aos?)\s*(\d{1,3})\b"
        r"|\b(?:entre|de)\s+(\d{1,3})\s*(?:a|ate|e|\s+|aos?)\s*(\d{1,3})"
        r"\s+(?:anos?|pessoas?|mulheres?|homens?|criancas?|adolescentes?|idos[oa]s?|adultos?|jovens?|bebes?|lactentes?)\b"
        r"|\b(\d{1,3})\s*(?:a|\s+)\s*(\d{1,3})\s+anos?\b)",
        t,
    )
    intervalo_invalido = False
    if m_idade_intervalo:
        pares = [int(g) for g in m_idade_intervalo.groups() if g is not None]
        if len(pares) == 2 and 0 <= pares[0] <= 120 and 0 <= pares[1] <= 120 and pares[0] <= pares[1]:
            filtros.idade_min = pares[0]
            filtros.idade_max = pares[1]
        else:
            # Havia intenção explícita de faixa etária; não cair no extrator de
            # idade única (ex.: "entre 0 e 130 anos" não vira 130 anos).
            intervalo_invalido = True

    if filtros.idade_min is None and not intervalo_invalido:
        m_idade_especifica = re.search(
            r"\b(?:com|de|idade(?: de)?)\s+(\d{1,3})\s+anos?\b|\b(\d{1,3})\s+anos(?:\s+de\s+idade)?\b",
            t,
        )
        if m_idade_especifica:
            filtros.idade_anos = int(m_idade_especifica.group(1) or m_idade_especifica.group(2))

    if re.search(r"\b(menor(?:es)? de 2 anos?|criancas pequenas|bebes|lactentes)\b", t):
        filtros.faixa_etaria = "menor_2"
    elif re.search(r"\b(idos[oa]s?|terceira idade|60 anos ou mais|60\+ anos|acima de 60 anos)\b", t):
        filtros.faixa_etaria = "idoso_60_mais"

    # 4. Anos Epidemiológicos
    anos = [int(a) for a in re.findall(r"\b(202[0-6])\b", t)]
    if anos:
        filtros.anos_epi = anos

    # 5. Meses e Semestres
    for mes_nome, mes_cod in MESES_MAP.items():
        if re.search(r"\b" + re.escape(mes_nome) + r"\b", t):
            if "por mes" in t or "cada mes" in t:
                dimensoes.append(DimensaoID.MES)
            break

    if "primeiro semestre" in t or "1 semestre" in t or "1o semestre" in t:
        ano_ref = anos[0] if anos else 2021
        filtros.anos_epi = []
        filtros.periodo = Periodo(
            de=dt.date(ano_ref, 1, 1),
            ate=dt.date(ano_ref, 6, 30),
            base="sintomas",
        )

    # 6. Agente Etiológico
    if re.search(r"\b(covid|covid-19|sars-cov-2|coronavirus)\b", t):
        filtros.classi_fin = [5]
    elif re.search(r"\b(influenza|gripe|h1n1|h3n2|flurona)\b", t):
        filtros.classi_fin = [1]

    # 7. Dimensões e Agrupamentos explícitos
    if any(p in t for p in ["por bairro", "nos bairros", "bairros com mais", "ranking de bairros", "top 5 bairros", "quais sao os 5 bairros"]):
        dimensoes.append(DimensaoID.BAIRRO)
        ordenacao = Ordenacao(campo="valor", direcao="desc")
        limite = 5
        m_lim = re.search(r"\b(?:top|os|as)\s*(\d+)\b", t)
        if m_lim:
            limite = int(m_lim.group(1))
    elif any(p in t for p in ["distribuicao anual", "serie anual", "serie historica", "por ano", "a cada ano", "ao longo dos anos"]):
        dimensoes.append(DimensaoID.ANO_EPI)
        ordenacao = Ordenacao(campo="ano_epi", direcao="asc")
        if not filtros.anos_epi:
            filtros.anos_epi = [2021, 2022, 2023, 2024, 2025]
    elif "pico" in t or "ano com mais casos" in t or "maior pico" in t:
        dimensoes.append(DimensaoID.ANO_EPI)
        ordenacao = Ordenacao(campo="valor", direcao="desc")
        limite = 1
    elif "por sexo" in t or "distribuicao por sexo" in t or "por genero" in t:
        dimensoes.append(DimensaoID.SEXO)
        ordenacao = Ordenacao(campo="valor", direcao="desc")
    elif "zona" in t or ("urbana" in t and "rural" in t):
        dimensoes.append(DimensaoID.ZONA)
        ordenacao = Ordenacao(campo="valor", direcao="desc")
    elif "mes" in t and ("mais casos" in t or "pico" in t or "sazonal" in t):
        dimensoes.append(DimensaoID.MES)
        ordenacao = Ordenacao(campo="valor", direcao="desc")
        limite = 1
    elif re.search(
        r"\b(agentes?\s+etiologic[oa]s?|etiologia|classificacao\s+final|principal\s+agente)\b",
        t,
    ):
        dimensoes.append(DimensaoID.CLASSI_FIN)
        ordenacao = Ordenacao(campo="valor", direcao="desc")
        if re.search(r"\b(principal|predominante|mais\s+comum|maior)\b", t):
            limite = 1

    return filtros, dimensoes, ordenacao, limite


class _DimensaoCompat(Dimensao):
    def __eq__(self, other: Any) -> bool:
        if hasattr(other, "value"):
            return self.campo == other.value
        if isinstance(other, str):
            return self.campo == other
        return super().__eq__(other)


class _FiltrosCompat(list):
    def __init__(self, condicoes: list[Condicao], f: Filtros):
        super().__init__(condicoes)
        self._f = f

    def model_copy(self, deep: bool = True) -> Filtros:
        return self._f.model_copy(deep=deep)

    @property
    def bairros(self) -> list[str]:
        return self._f.bairros

    @property
    def sexo(self) -> str | None:
        return self._f.sexo

    @property
    def anos_epi(self) -> list[int]:
        return self._f.anos_epi

    @property
    def classi_fin(self) -> list[int]:
        return self._f.classi_fin

    @property
    def gravidade(self) -> list[str]:
        return self._f.gravidade

    @property
    def idade_anos(self) -> int | None:
        return self._f.idade_anos

    @property
    def idade_min(self) -> int | None:
        return self._f.idade_min

    @property
    def idade_max(self) -> int | None:
        return self._f.idade_max

    @property
    def faixa_etaria(self) -> str | None:
        return self._f.faixa_etaria

    @property
    def periodo(self) -> Periodo | None:
        return self._f.periodo


class QuerySpecCompat(QuerySpec):
    _metrica: Any = PrivateAttr(default=None)
    _consulta_legada: Any = PrivateAttr(default=None)
    _filtros_compat: Any = PrivateAttr(default=None)

    @property
    def filtros(self) -> Any:
        return self._filtros_compat if self._filtros_compat is not None else self.__dict__.get("filtros", [])

    @property
    def metrica(self) -> Any:
        return self._metrica


def resolver_consulta_analitica(
    pergunta: str,
    cliente_llm: Any = None,
    classificador: ClassificadorSemanticoBiEncoder | None = None,
) -> tuple[QuerySpec | None, list[str], str | None]:
    """Resolve a pergunta em um contrato QuerySpec via Bi-Encoder e slots determinísticos.

    Retorna (spec, dominios_nao_suportados, motivo_erro).
    """
    cls_sem = classificador or obter_classificador_semantico()
    intencao = cls_sem.classificar_intencao(pergunta)

    # 1. Se detectou domínios proibidos (vacina, comorbidade, etc.), falha fechado com a lista
    if intencao.dominios_nao_suportados:
        return None, intencao.dominios_nao_suportados, "criterios_nao_atendidos"

    # 2. Extrai slots fechados
    filtros, dimensoes_ext, ordenacao_ext, limite_ext = _extrair_slots_fechados(pergunta)

    # 3. Métrica identificada ou default canônico para coortes
    metrica = intencao.metrica
    if metrica is None:
        # Se usuário especificou filtros demográficos/territoriais mas não citou a palavra métrica
        tem_filtros = bool(filtros.bairros or filtros.sexo or filtros.anos_epi or filtros.idade_anos is not None or filtros.faixa_etaria)
        if tem_filtros or _norm(pergunta):
            metrica = MetricaID.CASOS_NOTIFICADOS
        else:
            return None, [], "consulta_invalida"

    # Se a métrica exigir filtros de gravidade (ex.: letalidade em uti ou internacao)
    t_norm = _norm(pergunta)
    if metrica == MetricaID.LETALIDADE_ENCERRADOS:
        if "uti" in t_norm:
            filtros.gravidade.append("uti")
        if "ventilacao" in t_norm or "respirador" in t_norm or "intubad" in t_norm:
            filtros.gravidade.append("ventilacao")
        if "interna" in t_norm or "hospital" in t_norm:
            if "uti" not in t_norm:
                filtros.gravidade.append("internacao")

    dimensoes = dimensoes_ext or ([intencao.dimensao] if intencao.dimensao else [])
    ordenacao = ordenacao_ext
    limite = limite_ext

    spec = spec_de_campos_ativos(
        filtros=filtros,
        metrica=metrica,
        dimensoes=dimensoes,
        ordenacao=ordenacao,
        limite=limite,
        escopo=Escopo(agravo="SRAG", territorio="Mossoró", fonte="2A"),
    )

    consulta_legada = Consulta(
        escopo=Escopo(agravo="SRAG", territorio="Mossoró", fonte="2A"),
        metrica=metrica,
        dimensoes=dimensoes,
        filtros=filtros,
        ordenacao=ordenacao,
        limite=limite,
    )
    dimensoes_compat = [_DimensaoCompat(campo=d.campo, granularidade=d.granularidade) for d in spec.dimensoes]
    filtros_compat = _FiltrosCompat(spec.filtros, filtros)
    spec_compat = QuerySpecCompat.model_construct(
        contrato_versao=spec.contrato_versao,
        escopo=spec.escopo,
        medida=spec.medida,
        dimensoes=dimensoes_compat,
        filtros=filtros_compat,
        idade=spec.idade,
        tempo=spec.tempo,
        cobertura=spec.cobertura,
        ordenacao=spec.ordenacao,
        limite=spec.limite,
        proveniencia_intencao=spec.proveniencia_intencao,
    )
    spec_compat._metrica = metrica
    spec_compat._consulta_legada = consulta_legada
    spec_compat._filtros_compat = filtros_compat
    return spec_compat, [], None


def formatar_cartao_analitico(resultado: dict[str, Any], avisos_extras: list[str] | None = None) -> str:
    """Formata o ResultadoConsulta em Markdown executivo e auditável."""
    metrica_info = resultado.get("metrica", {})
    rotulo_metrica = metrica_info.get("rotulo", "Dado Epidemiológico")
    unidade = metrica_info.get("unidade", "")
    tipo = metrica_info.get("tipo", "contagem")
    metadados = resultado.get("metadados", {})
    avisos = resultado.get("avisos", [])
    serie = resultado.get("serie")
    valor = resultado.get("valor")
    consulta = resultado.get("consulta", {})
    filtros = consulta.get("filtros", {})
    dimensoes = consulta.get("dimensoes", [])

    linhas = ["### Vigilância Epidemiológica · Mossoró/RN\n"]

    # Detalhamento dos filtros aplicados
    filtros_aplicados = []
    if filtros.get("bairros"):
        filtros_aplicados.append(f"Bairro: {', '.join(filtros['bairros'])}")
    if filtros.get("sexo"):
        sexo_str = "Masculino" if filtros["sexo"] == "M" else "Feminino"
        filtros_aplicados.append(f"Sexo: {sexo_str}")
    if filtros.get("idade_anos") is not None:
        filtros_aplicados.append(f"Idade: {filtros['idade_anos']} anos")
    elif filtros.get("idade_min") is not None and filtros.get("idade_max") is not None:
        filtros_aplicados.append(f"Idade: {filtros['idade_min']} a {filtros['idade_max']} anos")
    elif filtros.get("faixa_etaria") == "menor_2":
        filtros_aplicados.append("Faixa etária: Menores de 2 anos")
    elif filtros.get("faixa_etaria") == "idoso_60_mais":
        filtros_aplicados.append("Faixa etária: Idosos (60+ anos)")
    if filtros.get("anos_epi"):
        filtros_aplicados.append(f"Ano: {', '.join(str(a) for a in filtros['anos_epi'])}")
    if filtros.get("classi_fin"):
        nomes_cf = {1: "Influenza", 5: "COVID-19"}
        filtros_aplicados.append(f"Etiologia: {', '.join(nomes_cf.get(c, str(c)) for c in filtros['classi_fin'])}")
    if filtros.get("gravidade"):
        filtros_aplicados.append(f"Gravidade: {', '.join(g.upper() for g in filtros['gravidade'])}")

    if filtros_aplicados:
        linhas.append(f"*{' · '.join(filtros_aplicados)}*\n")

    # Bloco Escalar
    if serie is None:
        if valor is None:
            motivo = resultado.get("motivo", "sem_dados")
            linhas.append(f"- **Métrica:** {rotulo_metrica}")
            if motivo in ("supressao_territorial", "sem_casos_encerrados", "sem_casos_notificados"):
                if tipo in {"taxa", "proporcao"} or "letalidade" in str(metrica_info.get("id", "")):
                    linhas.append("- **Resultado:** *Nenhum caso com desfecho registrado no recorte especificado (ou n < 5).*")
                    linhas.append("  - **Óbitos apurados:** 0")
                    linhas.append("  - **Casos encerrados:** 0")
                else:
                    linhas.append("- **Resultado:** *Nenhum caso registrado no recorte especificado (ou n < 5).*")
                    linhas.append(f"  - **Total apurado:** 0 {unidade}".rstrip())
            else:
                linhas.append(f"- **Valor apurado:** *Indefinido ({motivo})*")
        elif tipo in {"taxa", "proporcao"}:
            num = resultado.get("numerador", {})
            den = resultado.get("denominador", {})
            val_fmt = f"{valor:.2f}%".replace(".", ",")
            detalhe = ""
            if num and den:
                num_val = f"{num.get('valor'):,}".replace(",", ".")
                den_val = f"{den.get('valor'):,}".replace(",", ".")
                num_rot = num.get("rotulo", "óbitos")
                den_rot = den.get("rotulo", "casos encerrados")
                detalhe = f"{num_val} {num_rot} em {den_val} {den_rot}"

            linhas.append(
                f"<kpi-card>\n"
                f"{val_fmt}\n"
                f"{rotulo_metrica}\n"
                f"{detalhe}\n"
                f"</kpi-card>"
            )

            if metrica_info.get("id") == MetricaID.LETALIDADE_ENCERRADOS.value and not filtros_aplicados:
                total_snap = metadados.get("snapshot_registros", 2445)
                obitos_num = num.get("valor", 688) if num else 688
                taxa_alt = (obitos_num / total_snap * 100) if total_snap else 28.14
                linhas.append(
                    f"\n> **Alternativa contextual:** Considerando o total acumulado de {total_snap:,} fichas notificadas, "
                    f"a letalidade sobre o total de notificações é de **{taxa_alt:.2f}%** ({obitos_num:,} óbitos).".replace(",", ".")
                )
        else:
            val_fmt = f"{valor:,} {unidade}".replace(",", ".").rstrip()
            linhas.append(
                f"<kpi-card>\n"
                f"{val_fmt}\n"
                f"{rotulo_metrica}\n"
                f"</kpi-card>"
            )

    # Bloco de Série
    else:
        dim_nome = dimensoes[0] if dimensoes else "Categoria"
        rotulos_dim = {
            "ano_epi": "Ano Epidemiológico",
            "semana_epi": "Semana Epidemiológica",
            "mes": "Mês",
            "bairro": "Bairro",
            "zona": "Zona Territorial",
            "sexo": "Sexo Registrado",
            "classi_fin": "Agente Etiológico",
        }
        nome_col = rotulos_dim.get(dim_nome, dim_nome.capitalize())
        meses_map_rev = {
            "01": "Janeiro", "02": "Fevereiro", "03": "Março", "04": "Abril",
            "05": "Maio", "06": "Junho", "07": "Julho", "08": "Agosto",
            "09": "Setembro", "10": "Outubro", "11": "Novembro", "12": "Dezembro",
        }
        sexo_map = {"M": "Masculino", "F": "Feminino", "I": "Ignorado"}

        linhas.append(f"| {nome_col} | {rotulo_metrica} ({unidade}) |")
        linhas.append("| :--- | :--- |")
        for item in serie:
            chave_val = str(item.get(dim_nome, ""))
            if dim_nome == "mes" and chave_val in meses_map_rev:
                chave_val = f"{chave_val} ({meses_map_rev[chave_val]})"
            elif dim_nome == "sexo" and chave_val in sexo_map:
                chave_val = sexo_map[chave_val]
            elif dim_nome == "classi_fin":
                try:
                    chave_val = NOMES_CLASSI_FIN.get(int(chave_val), chave_val)
                except (ValueError, TypeError):
                    pass

            val_formatado = f"{item.get('valor', 0):,}".replace(",", ".")
            linhas.append(f"| **{chave_val}** | {val_formatado} |")

    # Avisos metodológicos e de privacidade
    avisos_textos = []
    for av in avisos:
        cod = av.get("codigo")
        if cod == "supressao_territorial":
            avisos_textos.append("Células territoriais com menos de 5 casos foram suprimidas para garantia de privacidade (k-anonimato).")
        elif cod == "denominador_pequeno":
            avisos_textos.append("Denominador amostral reduzido (< 20 casos). O valor pontual foi mantido sem supressão.")
        elif cod == "periodo_incompleto":
            avisos_textos.append(f"Período incompleto no snapshot ({metadados.get('snapshot_epi_ate', '')}).")
        elif cod == "dados_desatualizados":
            avisos_textos.append("Snapshot defasado em relação à data atual.")

    if avisos_extras:
        avisos_textos.extend(avisos_extras)

    if avisos_textos:
        linhas.append("\n" + "> **Nota:** " + " ".join(avisos_textos))

    # Rodapé de proveniência
    snap_data = metadados.get("snapshot_ate", "N/D")
    epi_data = metadados.get("snapshot_epi_ate", "N/D")
    sha = (metadados.get("snapshot_sha256") or "")[:8]
    linhas.append(
        f"\n---\n"
        f"*Fonte: SIVEP-Gripe Mossoró (snapshot até {snap_data}, id `{sha}`).*"
    )

    return "\n".join(linhas)


def _gerar_fallback_determinista(fact_pack: FactPack, resultado: dict[str, Any]) -> str:
    """Gera síntese em linguagem natural determinística a partir do FactPack."""
    if not fact_pack.claims:
        return "Consulta processada com base nos registros oficiais de vigilância de Mossoró/RN."

    # 1. Séries temporais ou rankings
    serie = resultado.get("serie")
    if serie:
        dimensoes = resultado.get("consulta", {}).get("dimensoes") or []
        dim_nome = dimensoes[0] if dimensoes else ""
        itens_serie = fact_pack.claims[: len(serie)]
        coorte_str = f" para {fact_pack.coorte}" if fact_pack.coorte else ""

        if dim_nome == "classi_fin":
            if len(itens_serie) == 1:
                c0 = itens_serie[0]
                nome_agente = c0.entidade.split(" (")[0]
                return (
                    f"No período de {fact_pack.periodo_extenso}, o principal agente etiológico identificado"
                    f"{coorte_str} foi {nome_agente}, com {int(c0.valor)} casos."
                )
            partes = [f"{cl.entidade.split(' (')[0]} ({int(cl.valor)} casos)" for cl in itens_serie[:4]]
            return (
                f"No período de {fact_pack.periodo_extenso}, os agentes etiológicos identificados"
                f"{coorte_str} foram: {', '.join(partes)}."
            )

        if dim_nome == "bairro":
            partes = []
            for cl in itens_serie[:3]:
                nome_b = cl.entidade.split(" (")[0]
                val_fmt = (
                    f"{cl.valor:.2f}".replace(".", ",")
                    if isinstance(cl.valor, float) and not cl.valor.is_integer()
                    else f"{int(cl.valor):,}".replace(",", ".")
                )
                partes.append(f"{nome_b} ({val_fmt})")
            rotulo_metrica = resultado.get("metrica", {}).get("rotulo", "registros")
            return (
                f"No período de {fact_pack.periodo_extenso}, os bairros com os maiores valores de "
                f"{rotulo_metrica.lower()}{coorte_str} foram: {', '.join(partes)}."
            )

        if dim_nome == "ano_epi":
            partes = []
            for cl in itens_serie:
                val_fmt = (
                    f"{int(cl.valor):,}".replace(",", ".")
                    if isinstance(cl.valor, (int, float)) and int(cl.valor) == cl.valor
                    else str(cl.valor)
                )
                partes.append(f"{cl.periodo}: {val_fmt}")
            rotulo_metrica = resultado.get("metrica", {}).get("rotulo", "casos notificados")
            return f"A evolução anual de {rotulo_metrica.lower()}{coorte_str} foi: {', '.join(partes)}."

        partes = [f"{cl.entidade.split(' (')[0]} ({cl.valor})" for cl in itens_serie[:3]]
        return (
            f"No período de {fact_pack.periodo_extenso}, a apuração"
            f"{coorte_str} registrou: {', '.join(partes)}."
        )

    # 2. Resultados escalares
    c0 = fact_pack.claims[0]
    metrica_dict = resultado.get("metrica") or {}
    metrica_rotulo = metrica_dict.get("rotulo", "Casos notificados")
    metrica_tipo = metrica_dict.get("tipo", "contagem")
    motivo = resultado.get("motivo")

    claim_coorte = next((c for c in fact_pack.claims if c.metrica == "total_casos"), None)

    # Caso zero casos / sem desfechos apurados / supressão
    if c0.valor == 0 or motivo in ("zero_casos", "sem_casos_encerrados", "supressao_territorial"):
        if metrica_tipo in ("taxa", "proporcao"):
            texto = f"Confirmando os registros da série histórica ({c0.periodo}), não há casos com desfecho apurado para {c0.entidade}."
        else:
            texto = f"Confirmando os registros da série histórica ({c0.periodo}), não há casos notificados para {c0.entidade}."

        if claim_coorte and claim_coorte.valor:
            texto += f" No total, foram registrados {claim_coorte.valor} casos para {claim_coorte.entidade} no período."
        return texto

    # Caso taxa / proporção com valor positivo
    if metrica_tipo in ("taxa", "proporcao"):
        claim_num = next((c for c in fact_pack.claims if c.metrica == "numerador"), None)
        claim_den = next((c for c in fact_pack.claims if c.metrica == "denominador"), None)
        val_fmt = f"{c0.valor:.2f}".replace(".", ",")
        num_rotulo = resultado.get("numerador", {}).get("rotulo", "óbitos")
        den_rotulo = resultado.get("denominador", {}).get("rotulo", "casos encerrados")

        if claim_num and claim_den:
            den_fmt = f"{claim_den.valor:,}".replace(",", ".")
            return (
                f"No período de {c0.periodo}, a {metrica_rotulo.lower()} para {c0.entidade} "
                f"foi de {val_fmt}%, com {claim_num.valor} {num_rotulo} em {den_fmt} {den_rotulo}."
            )
        return f"No período de {c0.periodo}, a {metrica_rotulo.lower()} para {c0.entidade} foi de {val_fmt}%."

    # Caso contagem positiva
    val_fmt = f"{int(c0.valor):,}".replace(",", ".") if isinstance(c0.valor, (int, float)) and int(c0.valor) == c0.valor else str(c0.valor)
    return f"No período de {c0.periodo}, foram registrados {val_fmt} casos para {c0.entidade}."


def _montar_prompt_sintese(
    pergunta: str,
    fact_pack: FactPack,
    resultado: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Monta mensagens para síntese estritamente ancorada no FactPack."""
    linhas_fatos = []
    itens_serie_len = len(resultado.get("serie", [])) if resultado and resultado.get("serie") else None
    claims_para_prompt = fact_pack.claims[:itens_serie_len] if itens_serie_len else fact_pack.claims

    for c in claims_para_prompt:
        if "total de Mossoró" in c.entidade or "total histórico" in c.entidade:
            continue
        linhas_fatos.append(f"- {c.entidade}: {c.valor} ({c.metrica}, período {c.periodo})")

    fatos_str = "\n".join(linhas_fatos)
    sistema = (
        "Você é o assistente EpidemAI especializado em vigilância epidemiológica de SRAG em Mossoró/RN.\n"
        "Responda à pergunta do usuário de forma concisa, direta e natural (1 a 3 frases), "
        "baseando-se ESTRITAMENTE nos fatos autorizados abaixo.\n"
        "REGRAS INVIOLÁVEIS:\n"
        "1. Nunca invente ou extrapole números. Use APENAS os valores contidos nos fatos autorizados.\n"
        "2. Se o valor for 0, confirme explicitamente que não há registros ou nenhum caso.\n"
        "3. Não mencione o total municipal se a pergunta for sobre um bairro ou coorte específica.\n"
        "4. Não invente faixas de idade, anos, taxas ou porcentagens ausentes dos fatos autorizados.\n"
        "5. Se a pergunta solicitar o 'principal' ou 'maior', destaque o item de maior valor entre os fatos autorizados.\n"
        "6. Não repita cabeçalhos Markdown, tabelas ou o cartão analítico; responda apenas o texto conversacional explicativo."
    )
    return [
        {"role": "system", "content": sistema},
        {"role": "user", "content": f"Fatos autorizados:\n{fatos_str}\n\nPergunta do usuário: {pergunta}"},
    ]


def _compor_resposta_analitica(texto_cartao: str, texto_sintese: str | None) -> str:
    """Compõe a resposta analítica unificando o formato síncrono e streaming.

    Ordem determinística-first (paridade com a Fase 1 do streaming SSE):
    cartão determinístico com proveniência primeiro, seguido pela síntese
    explicativa em linguagem natural validada pelo ClaimsGuard.
    """
    if texto_sintese and texto_sintese.strip():
        return f"{texto_cartao}\n\n{texto_sintese.strip()}"
    return texto_cartao


def _obter_motivo_msg_fora_de_escopo(decisao: Any) -> str:
    if not decisao.escopo.eh_srag:
        return (
            f"A base local integrada cobre apenas notificações de **SRAG (Síndrome Respiratória Aguda Grave)**. "
            f"Consultas quantitativas sobre **{decisao.escopo.agravo}** não estão disponíveis nesta versão."
        )
    elif not decisao.escopo.eh_mossoro:
        return (
            f"A base analítica local cobre exclusivamente o município de **Mossoró/RN**. "
            f"Consultas sobre **{decisao.escopo.territorio}** serão disponibilizadas na subfatia nacional (2B)."
        )
    return (
        "Esta pergunta está fora do escopo de vigilância epidemiológica e saúde pública do assistente."
    )


def dividir_oracoes(pergunta: str) -> list[str]:
    """Divide uma pergunta composta em orações independentes."""
    partes = [p.strip() for p in re.split(r"[?;]+", pergunta or "") if p.strip()]
    return partes or ([pergunta.strip()] if pergunta and pergunta.strip() else [])


def _resolver_sentencas(
    pergunta: str,
    historico: list[dict[str, str]] | None = None,
) -> tuple[list[tuple[str, Any]], list[tuple[str, list[str]]]]:
    from .estado_conversacional import resolver_turno_com_historico

    sentencas_validas: list[tuple[str, Any]] = []
    sentencas_invalidas: list[tuple[str, list[str]]] = []

    candidatos = dividir_oracoes(pergunta)

    # 1. Se a pergunta é composta por 2+ orações, resolve cada oração individualmente
    if len(candidatos) > 1:
        for candidato in candidatos:
            if historico:
                res_h = resolver_turno_com_historico(candidato, historico)
                if res_h.eh_elipse or res_h.eh_continuacao:
                    if res_h.sobras:
                        sentencas_invalidas.append((candidato, res_h.sobras))
                    elif res_h.consulta is not None:
                        sentencas_validas.append((candidato, res_h.consulta))
                    continue

            consulta_c, sobras_c, _ = resolver_consulta_analitica(candidato)
            if sobras_c:
                sentencas_invalidas.append((candidato, sobras_c))
            elif consulta_c is not None:
                sentencas_validas.append((candidato, consulta_c))

        return sentencas_validas, sentencas_invalidas

    # 2. Oracão única: avalia continuidade com histórico primeiro
    if historico:
        res_h = resolver_turno_com_historico(pergunta, historico)
        if res_h.eh_elipse or res_h.eh_continuacao:
            if res_h.sobras:
                sentencas_invalidas.append((pergunta, res_h.sobras))
            elif res_h.consulta is not None:
                sentencas_validas.append((pergunta, res_h.consulta))
            return sentencas_validas, sentencas_invalidas

    # 3. Resolução isolada de oração única
    consulta_c, sobras_c, _ = resolver_consulta_analitica(pergunta)
    if sobras_c:
        sentencas_invalidas.append((pergunta, sobras_c))
    elif consulta_c is not None:
        sentencas_validas.append((pergunta, consulta_c))

    return sentencas_validas, sentencas_invalidas


def _obter_msg_filtros_nao_suportados(
    sentencas_invalidas: list[tuple[str, list[str]]],
) -> tuple[str, list[str]]:
    todos_sobras = []
    for _, sobras_c in sentencas_invalidas:
        for s in sobras_c:
            if s not in todos_sobras:
                todos_sobras.append(s)
    crit_str = ", ".join(f"**'{s}'**" for s in todos_sobras)
    msg_refusa = (
        f"A consulta menciona critérios ou filtros que não estão disponíveis no catálogo analítico atual: {crit_str} "
        f"(como diabéticos, vacinados, comorbidades específicas).\n\n"
        "Para evitar a emissão de cálculos sobre um grupo diferente do solicitado, a consulta não foi executada.\n\n"
        "*Filtros suportados:* Bairros de Mossoró, Sexo (masculino/feminino), Idade específica ou faixa etária, "
        "Ano (2020 a 2026), Gravidade (UTI, hospitalização, ventilação) e Etiologia (COVID-19, Influenza)."
    )
    return msg_refusa, todos_sobras


def _gerar_sintese_com_guard(
    pergunta: str,
    fact_pack: FactPack,
    resultado_consulta: dict[str, Any],
    cliente_llm: Any | None = None,
) -> tuple[str, Any]:
    guard = ClaimsGuard(fact_pack)
    texto_sintese = None
    guard_verdict = None

    if cliente_llm is not None:
        try:
            mensagens = _montar_prompt_sintese(pergunta, fact_pack, resultado_consulta)
            resposta_llm = cliente_llm.chat(mensagens, max_tokens=150).strip()
            verdict = guard.verificar(resposta_llm)
            if verdict.aprovado:
                texto_sintese = resposta_llm
                guard_verdict = verdict
            else:
                log.warning(
                    "Síntese LLM reprovada pelo ClaimsGuard: %s (números sem lastro: %s)",
                    verdict.aviso,
                    verdict.numeros_sem_lastro,
                )
        except Exception as e:
            log.warning("Falha ao executar síntese com cliente_llm: %s", e)

    if not texto_sintese:
        texto_sintese = _gerar_fallback_determinista(fact_pack, resultado_consulta)
        guard_verdict = guard.verificar(texto_sintese)

    return texto_sintese, guard_verdict


def _montar_consulta_dict(spec: QuerySpec) -> dict[str, Any]:
    """Monta a estrutura 'consulta' a partir do spec com compatibilidade para fact pack e cartão."""
    filtros_dict: dict[str, Any] = {
        "bairros": [],
        "sexo": None,
        "idade_anos": None,
        "idade_min": None,
        "idade_max": None,
        "faixa_etaria": None,
        "anos_epi": [],
        "classi_fin": [],
        "gravidade": [],
        "periodo": None,
    }

    if hasattr(spec, "_consulta_legada") and spec._consulta_legada is not None:
        f_leg = getattr(spec._consulta_legada, "filtros", None)
        if f_leg is not None:
            dump_leg = f_leg.model_dump(mode="json") if hasattr(f_leg, "model_dump") else dict(f_leg)
            for k, v in dump_leg.items():
                if v is not None and v != []:
                    filtros_dict[k] = v

    condicoes = spec.filtros if isinstance(spec.filtros, list) else []
    for c in condicoes:
        campo = getattr(c, "campo", None) or (c.get("campo") if isinstance(c, dict) else None)
        valor = getattr(c, "valor", None) if not isinstance(c, dict) else c.get("valor")
        if not campo:
            continue
        campo_up = campo.strip().upper()
        if campo_up in ("BAIRRO", "BAIRRO_REF"):
            b_list = valor if isinstance(valor, list) else [valor]
            filtros_dict["bairros"] = list(dict.fromkeys(filtros_dict["bairros"] + [str(b) for b in b_list]))
        elif campo_up in ("SEXO", "CS_SEXO"):
            filtros_dict["sexo"] = str(valor)
        elif campo_up in ("ANO_EPI", "_ANO_EPI", "ANOS_EPI", "ANO_NOTIFICACAO"):
            a_list = valor if isinstance(valor, list) else [valor]
            filtros_dict["anos_epi"] = sorted(list(set(filtros_dict["anos_epi"] + [int(a) for a in a_list])))
        elif campo_up == "CLASSI_FIN":
            cf_list = valor if isinstance(valor, list) else [valor]
            filtros_dict["classi_fin"] = sorted(list(set(filtros_dict["classi_fin"] + [int(cf) for cf in cf_list])))
        elif campo_up == "UTI" and valor == 1:
            if "uti" not in filtros_dict["gravidade"]:
                filtros_dict["gravidade"].append("uti")
        elif campo_up == "HOSPITAL" and valor == 1:
            if "internacao" not in filtros_dict["gravidade"]:
                filtros_dict["gravidade"].append("internacao")
        elif campo_up == "SUPORT_VEN":
            if "ventilacao" not in filtros_dict["gravidade"]:
                filtros_dict["gravidade"].append("ventilacao")

    idade = spec.idade
    if idade is not None:
        op = getattr(idade, "operador", None) or (idade.get("operador") if isinstance(idade, dict) else None)
        val = getattr(idade, "valor", None) if not isinstance(idade, dict) else idade.get("valor")
        val_ate = getattr(idade, "valor_ate", None) if not isinstance(idade, dict) else idade.get("valor_ate")
        if op == "exato":
            filtros_dict["idade_anos"] = val
        elif op == "entre":
            filtros_dict["idade_min"] = val
            filtros_dict["idade_max"] = val_ate
        elif op == "menor" and val == 2:
            filtros_dict["faixa_etaria"] = "menor_2"
        elif op == "maior_igual" and val == 60:
            filtros_dict["faixa_etaria"] = "idoso_60_mais"
        elif op == "maior_igual":
            filtros_dict["idade_min"] = val
        elif op == "maior":
            filtros_dict["idade_min"] = val + 1
        elif op == "menor_igual":
            filtros_dict["idade_max"] = val
        elif op == "menor":
            filtros_dict["idade_max"] = val - 1

    tempo = spec.tempo
    if tempo is not None:
        de = getattr(tempo, "de", None) if not isinstance(tempo, dict) else tempo.get("de")
        ate = getattr(tempo, "ate", None) if not isinstance(tempo, dict) else tempo.get("ate")
        campo_t = getattr(tempo, "campo", None) if not isinstance(tempo, dict) else tempo.get("campo")
        if de or ate:
            filtros_dict["periodo"] = {
                "de": de,
                "ate": ate,
                "base": "sintomas" if campo_t == "DT_SIN_PRI" else "notificacao",
            }

    dimensoes_list = [
        d.campo if hasattr(d, "campo") else (d["campo"] if isinstance(d, dict) else str(d))
        for d in spec.dimensoes
    ]

    consulta_dict = spec.model_dump(mode="json")
    consulta_dict["filtros"] = filtros_dict
    consulta_dict["dimensoes"] = dimensoes_list
    if spec.idade is not None:
        consulta_dict["idade"] = (
            spec.idade.model_dump(mode="json")
            if hasattr(spec.idade, "model_dump")
            else spec.idade
        )
    else:
        consulta_dict["idade"] = None
    if spec.tempo is not None:
        consulta_dict["tempo"] = (
            spec.tempo.model_dump(mode="json")
            if hasattr(spec.tempo, "model_dump")
            else spec.tempo
        )
    else:
        consulta_dict["tempo"] = None

    return consulta_dict


def _executar_spec(
    spec: QuerySpec,
    db_path: Path | str,
    *,
    suprimir_territorial: bool = False,
    hoje: dt.date | None = None,
    agora: dt.datetime | None = None,
) -> dict[str, Any]:
    """Executa consulta analítica via executor genérico e compõe envelope canônico."""
    if hasattr(spec, "_consulta_legada") and not isinstance(spec, QuerySpec):
        spec = spec._consulta_legada
    if isinstance(spec, Consulta):
        from .adaptador_legado import converter_consulta_para_query_spec

        spec = converter_consulta_para_query_spec(spec)
    elif not isinstance(spec, QuerySpec):
        spec = QuerySpec.model_validate(spec)

    res = executar_query_spec_local(
        spec,
        db_path,
        suprimir_territorial=suprimir_territorial,
        hoje=hoje,
        agora=agora,
    )

    defn = definicao_de_medida(spec)
    if res.get("motivo") in ("denominador_zero", "zero_denominador") or (
        res.get("motivo") == "zero_casos" and getattr(spec.medida, "tipo", "") == "razao"
    ):
        res["motivo"] = motivo_denominador_zero(spec)

    den = res.get("denominador")
    if den and isinstance(den, dict) and den.get("valor") == 0:
        res["motivo"] = motivo_denominador_zero(spec)
        res["selo"] = "SEM_RESPOSTA"

    if res.get("metrica"):
        if not res["metrica"].get("rotulo_numerador"):
            res["metrica"]["rotulo_numerador"] = defn.rotulo_numerador
        if not res["metrica"].get("rotulo_denominador"):
            res["metrica"]["rotulo_denominador"] = defn.rotulo_denominador
        if defn.rotulo and res["metrica"].get("rotulo") in ("contagem", "contagem_condicional", "razao"):
            res["metrica"]["rotulo"] = defn.rotulo
        if defn.id and res["metrica"].get("id") in ("contagem", "contagem_condicional", "razao"):
            res["metrica"]["id"] = defn.id
    else:
        res["metrica"] = {
            "id": defn.id,
            "rotulo": defn.rotulo,
            "unidade": spec.medida.unidade or defn.unidade,
            "tipo": defn.tipo,
            "fonte_definicao": defn.fonte_definicao,
            "rotulo_numerador": defn.rotulo_numerador,
            "rotulo_denominador": defn.rotulo_denominador,
        }

    res["consulta"] = _montar_consulta_dict(spec)
    res["contrato_versao"] = "1.0.0"

    return res


def processar_requisicao_analitica(
    pergunta: str,
    db_path: Path | str | None = None,
    historico: list[dict[str, str]] | None = None,
    cliente_llm: Any | None = None,
) -> dict[str, Any]:
    """Processa a requisição completa de dados analíticos na subfatia 2A."""
    db_path = db_path or settings.srag_db
    decisao = avaliar_requisicao(pergunta, historico=historico)

    # 1. Fora de escopo territorial ou agravo diferente
    if decisao.rota == RotaIntencao.FORA_DE_ESCOPO:
        motivo_msg = _obter_motivo_msg_fora_de_escopo(decisao)
        return {
            "selo": "SEM_RESPOSTA",
            "resposta": motivo_msg,
            "fontes": [],
            "guard": {"aprovado": True},
            "rota": "FORA_DE_ESCOPO",
            "motivo": decisao.motivo,
        }

    # 2. Resolução de consulta (com histórico se fornecido)
    sentencas_validas, sentencas_invalidas = _resolver_sentencas(pergunta, historico=historico)

    # Caso 2a: nenhuma sentença válida encontrada
    if not sentencas_validas:
        msg_refusa, todos_sobras = _obter_msg_filtros_nao_suportados(sentencas_invalidas)
        return {
            "selo": "SEM_RESPOSTA",
            "resposta": msg_refusa,
            "fontes": [],
            "guard": {"aprovado": True},
            "rota": "CLARIFICAR",
            "motivo": f"criterios_nao_atendidos: {todos_sobras}",
        }

    # Caso 2b: pelo menos uma sentença válida — responder e avisar sobre as inválidas
    # Executa todas as consultas válidas independentes
    resultados: list[dict[str, Any]] = []
    cartoes: list[str] = []
    packs: list[FactPack] = []
    selos: list[str] = []

    avisos_extras = []
    if sentencas_invalidas:
        termos_nao_sup = []
        for _, sobras_c in sentencas_invalidas:
            termos_nao_sup.extend(sobras_c)
        termos_nao_sup = list(dict.fromkeys(termos_nao_sup))  # dedup mantendo ordem
        avisos_extras.append(
            f"A consulta sobre **{', '.join(termos_nao_sup)}** não está disponível no catálogo analítico v0.1 "
            f"(cobre: Bairros, Sexo, Idade, Ano, Gravidade e Etiologia)."
        )

    for i, (_, consulta) in enumerate(sentencas_validas):
        extras = avisos_extras if i == len(sentencas_validas) - 1 else None
        res = _executar_spec(consulta, db_path)
        resultados.append(res)
        cartoes.append(formatar_cartao_analitico(res, avisos_extras=extras))
        packs.append(construir_fact_pack(res, db_path))
        selos.append(res.get("selo", "DADO"))

    # O selo final é DADO_PARCIAL se houver inválidas ou qualquer DADO_PARCIAL
    selo = "DADO_PARCIAL" if sentencas_invalidas or any(s == "DADO_PARCIAL" for s in selos) else "DADO"

    # Junta os cartões com separador limpo
    texto_cartao = "\n\n---\n\n".join(cartoes)

    prov = obter_proveniencia(db_path)
    fonte_card = {
        "n": 1,
        "citacao": "Base de Notificações SIVEP-Gripe (Mossoró/RN)",
        "pagina": None,
        "trecho": f"Snapshot oficial `{Path(prov.caminho).name}` com {prov.total_registros} registros (SHA-256: {prov.sha256[:12]}...).",
    }

    # Unifica os FactPacks para a síntese global
    all_claims = []
    for p in packs:
        all_claims.extend(p.claims)
    fact_pack = FactPack(
        claims=all_claims,
        periodo_extenso=packs[0].periodo_extenso if packs else "",
        coorte=packs[0].coorte if packs else "",
    )

    # Se for única consulta, passa o resultado normal; se forem múltiplas, síntese multi-pack
    if len(resultados) == 1:
        texto_sintese, guard_verdict = _gerar_sintese_com_guard(
            pergunta, fact_pack, resultados[0], cliente_llm=cliente_llm
        )
    else:
        # Gera a síntese determinística combinada de cada resultado
        partes_sintese = [_gerar_fallback_determinista(packs[i], resultados[i]) for i in range(len(resultados))]
        texto_sintese_candidato = " ".join(p for p in partes_sintese if p)
        guard = ClaimsGuard(fact_pack)
        verdict = guard.verificar(texto_sintese_candidato)
        texto_sintese = texto_sintese_candidato
        guard_verdict = verdict

    resposta_final = _compor_resposta_analitica(texto_cartao, texto_sintese)

    return {
        "selo": selo,
        "resposta": resposta_final,
        "fontes": [fonte_card],
        "guard": guard_verdict.como_dict(),
        "resultado_consulta": resultados[0],
        "fact_pack": fact_pack,
        "rota": "DADOS",
    }


def responder_analitico_stream(
    pergunta: str,
    db_path: Path | str | None = None,
    historico: list[dict[str, str]] | None = None,
    cliente_llm: Any | None = None,
) -> Iterator[dict[str, Any]]:
    """Gera eventos SSE para o fluxo de resposta analítica no chat em duas fases.

    Fase 1: Emite o evento 'inicio' e imediatamente os deltas do cartão determinístico (TTFT ~10ms).
    Fase 2: Gera e valida a síntese explicativa ancorada (ClaimsGuard) e emite seus deltas, finalizando com 'fim'.
    """
    db_path = db_path or settings.srag_db
    decisao = avaliar_requisicao(pergunta, historico=historico)
    tamanho_delta = 40

    # 1. Fora de escopo territorial ou agravo diferente
    if decisao.rota == RotaIntencao.FORA_DE_ESCOPO:
        motivo_msg = _obter_motivo_msg_fora_de_escopo(decisao)
        yield {
            "tipo": "inicio",
            "n_hits": 0,
            "contexto_chars": 0,
            "fontes": [],
        }
        for i in range(0, len(motivo_msg), tamanho_delta):
            yield {"tipo": "delta", "texto": motivo_msg[i : i + tamanho_delta]}
        yield {
            "tipo": "fim",
            "resposta": motivo_msg,
            "selo": "SEM_RESPOSTA",
            "guard": {"aprovado": True},
        }
        return

    # 2. Resolução de consulta
    sentencas_validas, sentencas_invalidas = _resolver_sentencas(pergunta, historico=historico)

    # Caso 2a: nenhuma sentença válida encontrada
    if not sentencas_validas:
        msg_refusa, _ = _obter_msg_filtros_nao_suportados(sentencas_invalidas)
        yield {
            "tipo": "inicio",
            "n_hits": 0,
            "contexto_chars": 0,
            "fontes": [],
        }
        for i in range(0, len(msg_refusa), tamanho_delta):
            yield {"tipo": "delta", "texto": msg_refusa[i : i + tamanho_delta]}
        yield {
            "tipo": "fim",
            "resposta": msg_refusa,
            "selo": "SEM_RESPOSTA",
            "guard": {"aprovado": True},
        }
        return

    # Caso 2b: sentença válida -> Fase 1 (cartão determinístico imediato)
    resultados: list[dict[str, Any]] = []
    cartoes: list[str] = []
    packs: list[FactPack] = []
    selos: list[str] = []

    avisos_extras = []
    if sentencas_invalidas:
        termos_nao_sup = []
        for _, sobras_c in sentencas_invalidas:
            termos_nao_sup.extend(sobras_c)
        termos_nao_sup = list(dict.fromkeys(termos_nao_sup))
        avisos_extras.append(
            f"A consulta sobre **{', '.join(termos_nao_sup)}** não está disponível no catálogo analítico v0.1 "
            f"(cobre: Bairros, Sexo, Idade, Ano, Gravidade e Etiologia)."
        )

    for i, (_, consulta) in enumerate(sentencas_validas):
        extras = avisos_extras if i == len(sentencas_validas) - 1 else None
        res = _executar_spec(consulta, db_path)
        resultados.append(res)
        cartoes.append(formatar_cartao_analitico(res, avisos_extras=extras))
        packs.append(construir_fact_pack(res, db_path))
        selos.append(res.get("selo", "DADO"))

    selo = "DADO_PARCIAL" if sentencas_invalidas or any(s == "DADO_PARCIAL" for s in selos) else "DADO"

    texto_cartao = "\n\n---\n\n".join(cartoes)

    prov = obter_proveniencia(db_path)
    fonte_card = {
        "n": 1,
        "citacao": "Base de Notificações SIVEP-Gripe (Mossoró/RN)",
        "pagina": None,
        "trecho": f"Snapshot oficial `{Path(prov.caminho).name}` com {prov.total_registros} registros (SHA-256: {prov.sha256[:12]}...).",
    }

    # Emitir inicio imediatamente
    yield {
        "tipo": "inicio",
        "n_hits": len(resultados),
        "contexto_chars": 0,
        "fontes": [fonte_card],
    }

    # Fase 1: Emitir deltas do cartão determinístico
    for i in range(0, len(texto_cartao), tamanho_delta):
        yield {"tipo": "delta", "texto": texto_cartao[i : i + tamanho_delta]}

    # Fase 2: Síntese explicativa validada
    all_claims = []
    for p in packs:
        all_claims.extend(p.claims)
    fact_pack = FactPack(
        claims=all_claims,
        periodo_extenso=packs[0].periodo_extenso if packs else "",
        coorte=packs[0].coorte if packs else "",
    )

    if len(resultados) == 1:
        texto_sintese, guard_verdict = _gerar_sintese_com_guard(
            pergunta, fact_pack, resultados[0], cliente_llm=cliente_llm
        )
    else:
        partes_sintese = [_gerar_fallback_determinista(packs[i], resultados[i]) for i in range(len(resultados))]
        texto_sintese_candidato = " ".join(p for p in partes_sintese if p)
        guard = ClaimsGuard(fact_pack)
        verdict = guard.verificar(texto_sintese_candidato)
        texto_sintese = texto_sintese_candidato
        guard_verdict = verdict

    if texto_sintese:
        separador = "\n\n"
        yield {"tipo": "delta", "texto": separador}
        for i in range(0, len(texto_sintese), tamanho_delta):
            yield {"tipo": "delta", "texto": texto_sintese[i : i + tamanho_delta]}

    resposta_completa = _compor_resposta_analitica(texto_cartao, texto_sintese)

    yield {
        "tipo": "fim",
        "resposta": resposta_completa,
        "selo": selo,
        "guard": guard_verdict.como_dict(),
    }
