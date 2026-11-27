"""Validações estruturais, temporais, lexicais e pós-alinhamento das realizações LLM."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection
from datetime import date
import re
from typing import Any
import unicodedata

from ..alinhador_spans import (
    ResultadoAlinhamentoV7,
    SpecComponenteBlueprint,
    alinhar_marcadores_inline,
)
from ..auditoria_vazamento import extrair_aberturas_proibidas
from ..planejador_blueprints import BlueprintExemploV7
from ..recursos import (
    AGRAVOS_POR_NOME,
    ESTILOS_SUPERFICIE,
    EXPRESSOES_CONECTIVO_EXPLICITO_PROIBIDAS_IMPLICITA,
    PERFIS_AGRAVOS,
    SUBGRUPOS_CATALOGO,
    detectar_qualquer_local_texto,
    detectar_vazamento_local_texto,
    eh_ms_institucional,
)
from ..tempo_canonico import validar_datas_texto_envelope
from .prompts import (
    CONFIG_VALIDACAO_PADRAO,
    DEFAULT_MODEL_ID,
    ConfigValidacaoRealizacao,
    calcular_prompt_hash_instrucoes,
)


# --------------------------------------------------------------------------------------
# Normalização e léxicos
# --------------------------------------------------------------------------------------

_RE_MARCADOR_INLINE = re.compile(r"\[\[c\d+\|(.*?)\]\]", flags=re.DOTALL)
_RE_ANO_MENCIONADO = re.compile(r"\b(20\d{2})\b")
_RE_NAO_ALNUM = re.compile(r"[^0-9a-z]+")
_RE_TB_SIGLA_MAIUSCULA = re.compile(r"\bTB\b")
_RE_TB_CONTEXTO_DOENCA = re.compile(r"\b(?:de|por|com|sobre|para|contra)\s+tb\b|\btb\s+pulmonar\b")


def _sem_acentos_lower(texto: str) -> str:
    base = unicodedata.normalize("NFD", str(texto))
    return "".join(c for c in base if unicodedata.category(c) != "Mn").lower()


def _normalizar_frase(texto: str) -> str:
    """Minúsculas, sem acentos, pontuação → espaço, espaços colapsados."""
    return _RE_NAO_ALNUM.sub(" ", _sem_acentos_lower(texto)).strip()


def _contem_frase(texto_norm: str, frase_norm: str) -> bool:
    return bool(frase_norm) and f" {frase_norm} " in f" {texto_norm} "


def _strip_marcadores_inline(texto: str) -> str:
    return _RE_MARCADOR_INLINE.sub(r"\1", unicodedata.normalize("NFC", texto))


def _compilar(padroes: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p) for p in padroes)


_RE_MARCADORES_DEPENDENCIA = _compilar((
    r"\bcom base (?:n|d)\w*", r"\ba partir d\w+", r"\bconsiderando\b", r"\blevando em conta\b", r"\bem seguida\b", r"\bna sequencia\b",
    r"\be depois\b", r"^(?:e\s+)?depois\b", r"\bdepois d(?:isso|esse|essa|esses|essas|aquilo)\b", r"\bpor fim\b", r"\bpor ultimo\b",
    r"\bcruzando\b", r"\bcombinando\b", r"\bsomando\b", r"\bjuntando\b", r"\breunindo\b",
    r"\busando (?:ess[ea]s?|amb[oa]s)\b", r"\bdentro d(?:ess[ea]s?)\b",
    r"\bquanto a (?:el[ea]s?)\b", r"\bsobre (?:tal|tais|ess[ea]s?|est[ea]s?)\b", r"\ba seguir\b",
    r"\bem funcao d\w+", r"\bpartindo d\w+", r"\bbaseando se\b", r"\bja que\b",
    r"\bcom isso\b", r"\bdiante d(?:isso|esse|essa|esses|essas|aquilo)\b", r"\bportanto\b",
    r"\bsendo assim\b", r"\bdesse modo\b", r"\bnesse sentido\b",
    r"\bconfrontando\b", r"\brelacionando\b", r"\barticulando\b", r"\bquanto a ess[ea]s?\b",
    r"\bpara (?:isso|ess[ea]s?|est[ea]s?|tal|tais)\b",
    r"\bvoltando (?:a|ao|as|aos|aquel[ae]s?)\b", r"\bretomando\b",
    r"\bseguindo (?:ness[ae]|ess[ae]|est[ae]|naquel[ae]|aquel[ae])\b",
    r"\bem complemento a\b",
    r"\baproveitando ess[ea]s? (?:tema|agravo|recorte|contexto|cenario|caso|levantamento|ponto|assunto)\b",
    r"\b(?:sobre|para|quanto a|em relacao a) (?:[oa]s?|aquel[ae]s?) mesm[oa]s?\b",
    r"\b(?:sobre [oa]s?|(?:em relacao|quanto|referente) (?:ao|a|aos|as)) (?:demanda|investigacao|situacao|consulta|pergunta|levantamento|cenario|caso|tema|recorte|ponto|agravo|doenca|patologia)s? inicia(?:l|is)\b",
    r"\b(?:mantendo o foco|com foco) (?:ness[ea]s?|nest[ea]s?|naquel[ea]s?|n[oa] mesm[oa]|n[oa] (?:recorte|cenario|tema|ponto|levantamento|agravo) inicia(?:l|is))\b",
    r"\bmantendo ess[ea]s? mesm[oa]s?\b",
    r"\b(?:e )?(?:ness[ea]|n[oa]) mesm[oa] (?:recorte|contexto|cenario|levantamento|tema)\b",
    r"\bainda (?:sobre|ness[ea]) (?:(?:[oa] )?(?:cenario|agravo|tema|serie|monitoramento|levantamento|recorte|ponto|contexto)\s+(?:inicial|original|de origem|anteriores?)|(?:ess[ea]s?|est[ea]s?|mesm[oa]s?|ponto|recorte))\b",
    r"\b(?:cruz|integr)(?:e|em|emos|ar)\s+(?:ess[ea]s?|amb[oa]s|[oa]s\s+dois|[oa]s\s+duas)\b",
    r"\bcitad[oa]s? inicialmente\b",
    r"\breferente (?:ao?|as|aos) (?:ess[ea]s?|est[ea]s?|mesm[oa]s?)\b",
    r"\bem relacao (?:ao|a|aos|as) mesm[oa]s?\b",
    r"\b(?:sobre|antes de)$",
))
_RE_MARCADORES_COORDENACAO = _compilar((
    r"\be\b", r"\balem disso\b", r"\badicionalmente\b", r"\btambem\b", r"\baproveitando\b", r"\bainda\b", r"\bbem como\b",
    r"\bpor outro lado\b", r"\bparalelamente\b", r"\bmas\b", r"\bquanto a\b", r"\be sobre\b", r"\bademais\b",
))
_RE_MARCADORES_COORDENACAO_FORTES = _compilar((
    r"\balem disso\b", r"\badicionalmente\b", r"\btambem\b", r"\baproveitando\b", r"\bainda\b", r"\bbem como\b",
    r"\bpor outro lado\b", r"\bparalelamente\b", r"\bquanto a\b", r"\be sobre\b", r"\bademais\b",
))
_RE_ANAFORA = re.compile(
    r"\b(?:dess[aeo]s?|ness[aeo]s?|nest[aeo]s?|dest[aeo]s?|diss[o]|niss[o]|ess[aeo]s?|est[aeo]s?|aquel[ea]s?|"
    r"daquel[ea]s?|naquel[ea]s?|del[ea]s?|nel[ea]s?|mesm[oa]s?|ambos|ambas|eles|elas|"
    r"citad[oa]s?|mencionad[oa]s?|referid[oa]s?|anteriores|acima|tal|tais|seguintes)\b",
)

_PISTAS_METRICA: dict[str, tuple[str, ...]] = {
    _sem_acentos_lower(k): v
    for k, v in {
        "total absoluto de notificações": (r"notifica", r"total", r"quantos", r"quantas", r"quantidade", r"casos", r"numero de"),
        "número de óbitos confirmados": (r"obito", r"morte", r"morr", r"falec", r"letal"),
        "taxa de mortalidade por 100 mil habitantes": (r"mortalidade", r"100 ?mil", r"100 ?000", r"cem mil"),
        "incidência acumulada": (r"incidencia",),
        "mediana de dias entre sintomas e coleta": (r"mediana", r"dias", r"tempo", r"coleta", r"intervalo"),
        "distribuição por faixa etária": (r"faixa", r"idade", r"etaria", r"distribuicao", r"perfil"),
        "série semanal comparada ao ano anterior": (r"semanal", r"serie", r"ano anterior", r"mesmo periodo", r"evolucao", r"comparad"),
        "percentual de encerramento oportuno em 60 dias": (r"encerr", r"60 dias", r"oportun", r"percentual", r"proporcao"),
        "taxa de letalidade hospitalar": (r"letalidade", r"hospitalar"),
        "proporção de internações em UTI": (r"\buti\b", r"internac", r"proporcao", r"intensiv"),
        "taxa de positividade em RT-PCR": (r"positividade", r"pcr", r"positiv"),
        "excesso de internações respiratórias": (r"excesso", r"internac"),
    }.items()
}

_STOPWORDS_SUBGRUPO: frozenset[str] = frozenset({
    "pessoas", "pacientes", "casos", "populacao", "membros", "doenca", "cronica", "confirmados",
    "tratados", "residentes", "vinculados", "vivendo", "evoluiram", "relacionados", "para", "pelo",
    "pela", "pelos", "pelas", "como", "entre", "sobre", "acima", "mais", "menos", "anos", "dias",
    "ultima", "dose", "fase", "tipo", "leito", "contato", "direto", "possivel", "criterio", "sexo",
    "ensino", "zona", "dengue", "chikungunya", "covid", "influenza", "sars", "cov", "subtipo",
    "sorotipo", "variante", "municipio",
})

_OVERRIDES_PISTAS_SUBGRUPO: dict[str, tuple[str, ...]] = {
    _sem_acentos_lower(k): v
    for k, v in {
        "pessoas do sexo masculino": (r"\bmasculin", r"\bhomens\b"),
        "pessoas do sexo feminino": (r"\bfeminin", r"\bmulheres\b"),
        "menores de 1 ano": (r"menor(?:es)? de 1", r"menos de 1", r"lactent", r"\b1 ano\b"),
        "crianças de 1 a 4 anos": (r"1 a 4", r"1 4 anos", r"crianc"),
        "crianças menores de 5 anos": (r"crianc", r"menor(?:es)? de 5", r"menos de 5", r"pediatr", r"\b5 anos\b"),
        "crianças de 5 a 11 anos": (r"5 a 11", r"5 11", r"crianc"),
        "adolescentes de 12 a 17 anos": (r"adolescen", r"12 a 17", r"12 17"),
        "adultos de 18 a 59 anos": (r"adult", r"18 a 59", r"18 59"),
        "idosos acima de 60 anos": (r"idos", r"\b60\b", r"terceira idade"),
        "idosos com 80 anos ou mais": (r"idos", r"\b80\b", r"octogenar"),
        "população preta": (r"pret[oa]s?\b", r"negr[oa]s?\b"),
        "pessoas sem escolaridade": (r"sem escolar", r"analfabet"),
        "gestantes": (r"gestan", r"gravid"),
        "gestantes no 1º trimestre": (r"1[o]? trimestre", r"primeiro trimestre", r"gestan"),
        "gestantes no 2º trimestre": (r"2[o]? trimestre", r"segundo trimestre", r"gestan"),
        "gestantes no 3º trimestre": (r"3[o]? trimestre", r"terceiro trimestre", r"gestan"),
        "puérperas até 45 dias pós-parto": (r"puerper", r"pos parto"),
        "pacientes com comorbidades cardiovasculares": (r"cardio", r"comorbid"),
        "pessoas vivendo com imunossupressão": (r"imunossup", r"imunodepr", r"imunocomprom"),
        "casos hospitalizados em leito de UTI": (r"\buti\b", r"intensiv", r"hospitaliz"),
        "pacientes em suporte ventilatório invasivo": (r"ventilat", r"invasiv", r"intubad"),
        "pacientes em suporte ventilatório não invasivo": (r"ventilat", r"nao invasiv"),
        "profissionais de saúde": (r"profission", r"trabalhador", r"saude"),
        "casos de dengue com sorotipo DENV-1": (r"denv ?1", r"sorotipo 1"),
        "casos de dengue com sorotipo DENV-2": (r"denv ?2", r"sorotipo 2"),
        "casos de dengue com sorotipo DENV-3": (r"denv ?3", r"sorotipo 3"),
        "casos de dengue com sorotipo DENV-4": (r"denv ?4", r"sorotipo 4"),
        "casos de influenza A subtipo H1N1pdm09": (r"h1n1",),
        "casos de influenza A subtipo H3N2": (r"h3n2",),
        "casos de variante Ômicron de SARS-CoV-2": (r"omicron",),
    }.items()
}


def _construir_pistas_subgrupo() -> dict[str, tuple[str, ...]]:
    mapa: dict[str, tuple[str, ...]] = dict(_OVERRIDES_PISTAS_SUBGRUPO)
    for sg in SUBGRUPOS_CATALOGO:
        chave = _sem_acentos_lower(sg.texto)
        if chave in mapa:
            continue
        toks = [t for t in _normalizar_frase(sg.texto).split() if len(t) >= 4 and t not in _STOPWORDS_SUBGRUPO]
        pistas = tuple(rf"\b{re.escape(t[:6])}" for t in dict.fromkeys(toks))
        if pistas:
            mapa[chave] = pistas
    return mapa


_PISTAS_SUBGRUPO: dict[str, tuple[str, ...]] = _construir_pistas_subgrupo()

_RE_METRICA_FORTE = re.compile(
    r"\b(?:mortalidade|letalidade|incidencia|obitos?|mediana|positividade|encerramento|excesso)\b",
)
_RE_SUBGRUPO_FORTE = re.compile(
    r"\b(?:sexo masculino|sexo feminino|idosos?|criancas?|adolescentes?|gestantes?|puerperas?|"
    r"indigenas?|quilombolas?|imunossuprimidos?|imunossupressao|cardiovasculares?|diabet(?:es|icos?)|"
    r"asmaticos?|obesidade|obesos?|tabagistas?|zona rural|zona urbana|periurbana|"
    r"profissionais de saude|ensino fundamental|ensino medio|ensino superior|analfabetos?|"
    r"vacinados?|autoctones?|importados?|nosocomiais?|suporte ventilatorio)\b",
)

_UFS_EXCETO_SE = "AC|AL|AM|AP|BA|CE|DF|ES|GO|MA|MG|MS|MT|PA|PB|PE|PI|PR|RJ|RN|RO|RR|RS|SC|SP|TO"
_RE_UF_SIGLA_CONTEXTO = re.compile(
    rf"(?:\b(?i:em|no|na|nos|nas|de|do|da|para|pra)\s+|/)((?:{_UFS_EXCETO_SE})\b|SE\b(?!\s*[-/:]?\s*0*\d{{1,2}}\b))",
)
_RE_PA_PRONTO_ATENDIMENTO = re.compile(r"\bpronto[\s\-]?atendimento\s*\(\s*$", flags=re.IGNORECASE)
_RE_ESTADO_NOME = re.compile(
    r"\b(?:acre|alagoas|amapa|amazonas|bahia|ceara|distrito federal|espirito santo|goias|maranhao|"
    r"mato grosso(?: do sul)?|minas gerais|paraiba|parana|pernambuco|piaui|rio de janeiro|"
    r"rio grande do (?:norte|sul)|rondonia|roraima|santa catarina|sao paulo|sergipe|tocantins|brasil)\b",
)
_RE_PARA_ESTADO = re.compile(r"\bPará\b")

_RE_PERIODO_EXPLICITO_CLAR = re.compile(
    r"\b20\d{2}\b"
    r"|\b(?:SEs?|semanas?\s+epidemiol[oó]gicas?)\s*0*\d{1,2}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|(?:\bdia\s+|\b(?:em|desde|at[eé]|entre|de|a)\s+)\d{1,2}/\d{1,2}\b(?!\s+(?:d[oa]s?)\b)(?!/)"
    r"|\b(?:em|de|desde|at[eé]|durante|para|no\s+m[eê]s\s+de)\s+(?:janeiro|fevereiro|mar[çc]o|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)\b"
    r"|\b(?:[1-4][ºo°]?|primeiro|segundo|terceiro|quarto)\s+(?:trimestres?|semestres?|trim|sem|tri)\b",
    flags=re.IGNORECASE,
)
_RE_24_7 = re.compile(r"\b24\s*/\s*7\b")
_RE_DATA_BARRA_RAW = re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b(?!\s+(?:d[oa]s?)\b)")
_RE_PERIODO_RELATIVO_CLAR = re.compile(
    r"\b(?:ultim[oa]s?\s+(?:\d+\s+)?(?:dias?|semanas?|mes|meses|anos?|trimestres?|semestres?)"
    r"|(?:mes|ano|semana|trimestre|semestre)\s+passad[oa]|(?:este|esse|neste|nesse)\s+(?:mes|ano|trimestre|semestre))\b",
)
_RE_TEMPO_PRESENCA = re.compile(
    r"\b(?:20\d{2}|ses? \d{1,2}|semanas? epidemiologicas?|semanas?|meses|janeiro|fevereiro|marco|abril|maio|junho|julho|"
    r"agosto|setembro|outubro|novembro|dezembro|trimestre|semestre|bimestre|quadrimestre|ultim[oa]s?|passad[oa]s?|"
    r"[1-4][o]?\s*(?:trim|tri)|q[1-4]|"
    r"ano anterior|anterior|corrente|atual|hoje|ontem)\b",
)
_RE_METAROTULO_OU_JARGAO_PROIBIDO = re.compile(
    r"\b(?:sem recorte de periodo|sem recorte temporal|sem especificar(?: o| a)?|"
    r"ainda em aberto|ainda nao definido|sem dizer se quer|"
    r"previsao deterministica|deterministic[oa]s?)\b",
)
_RE_ANAFORA_METRICA = re.compile(
    r"\b(?:mesm[oa]s?\s+(?:indicador|metrica|taxa|indice|serie|calculo|medida|levantamento)|"
    r"(?:ess[ea]|est[ea]|aquel[ea])\s+(?:mesm[oa]\s+)?(?:indicador|metrica|taxa|indice|serie|calculo|medida))\b",
)
_AGRAVOS_RESPIRATORIOS_GRUPO: frozenset[str] = frozenset(
    {"SRAG", "influenza A", "COVID-19", "vírus sincicial respiratório (VSR)"},
)
_MESES_NOMES_NORM: tuple[tuple[str, str], ...] = (
    ("janeiro", "jan"),
    ("fevereiro", "fev"),
    ("marco", "mar"),
    ("abril", "abr"),
    ("maio", "mai"),
    ("junho", "jun"),
    ("julho", "jul"),
    ("agosto", "ago"),
    ("setembro", "set"),
    ("outubro", "out"),
    ("novembro", "nov"),
    ("dezembro", "dez"),
)
_ORDINAIS_TEXTO: dict[int, tuple[str, ...]] = {
    1: ("1", "1o", "primeiro", "q1"),
    2: ("2", "2o", "segundo", "q2"),
    3: ("3", "3o", "terceiro", "q3"),
    4: ("4", "4o", "quarto", "q4"),
}
_RE_SE_NUMEROS = re.compile(
    r"\b(?:ses?|semanas?(?:\s+epidemiologicas?)?)\s*0*(\d{1,2})"
    r"(?:\s*(?:ate\s+as?|a|e|ate|as?)?\s*(?:(?:ses?|semanas?(?:\s+epidemiologicas?)?)\s*)?0*(\d{1,2}))?\b",
)
_MAPA_ORDINAIS_NORMA: dict[str, int] = {
    tok: num for num, toks in _ORDINAIS_TEXTO.items() for tok in toks
}


def _periodo_explicito(raw: str, norm: str) -> bool:
    sem_24_7 = _RE_24_7.sub(" ", raw)
    return bool(_RE_PERIODO_EXPLICITO_CLAR.search(sem_24_7) or _RE_PERIODO_RELATIVO_CLAR.search(norm))


def _tem_mencao_temporal(raw: str, norm: str) -> bool:
    sem_24_7 = _RE_24_7.sub(" ", raw)
    return bool(_RE_TEMPO_PRESENCA.search(norm) or _RE_DATA_BARRA_RAW.search(sem_24_7))


# --------------------------------------------------------------------------------------
# Validações pré-alinhamento
# --------------------------------------------------------------------------------------


def _anos_extras_blueprint(bp: BlueprintExemploV7) -> set[int]:
    extras: set[int] = set()
    for c in bp.componentes:
        if c.decisao in {"nao_respondível", "nao_respondivel", "fora_escopo"}:
            desc = str(c.slots.get("descricao_motivo", ""))
            for m in _RE_ANO_MENCIONADO.findall(desc):
                extras.add(int(m))
    return extras


_RE_ANO_DOC_REF = re.compile(r"\b(?:19|20)\d{2}\b")
_RE_MARCADOR_POR_CID = re.compile(r"\[\[(c\d+)\|(.*?)\]\]", flags=re.DOTALL)


def _mascarar_anos_ancora_documental(bp: BlueprintExemploV7, perg_raw: str) -> str:
    """Mascara anos literalmente citados em ``ancora_manual.trecho_referencia`` apenas dentro do span documental."""
    anos_doc_por_cid: dict[str, set[str]] = {}
    for c in bp.componentes:
        if c.decisao != "documental":
            continue
        anc = c.slots.get("ancora_manual")
        if isinstance(anc, dict) and anc.get("trecho_referencia"):
            anos = set(_RE_ANO_DOC_REF.findall(str(anc["trecho_referencia"])))
            if anos:
                anos_doc_por_cid[c.id] = anos
    if not anos_doc_por_cid:
        return _strip_marcadores_inline(perg_raw)

    def _substituir(m: re.Match[str]) -> str:
        cid, corpo = m.group(1), m.group(2)
        anos_cid = anos_doc_por_cid.get(cid)
        if not anos_cid:
            return corpo
        return _RE_ANO_DOC_REF.sub(lambda ym: "<ANO_DOC>" if ym.group(0) in anos_cid else ym.group(0), corpo)

    return _RE_MARCADOR_POR_CID.sub(_substituir, unicodedata.normalize("NFC", perg_raw))


def _checar_vazamento_temporal(
    bp: BlueprintExemploV7,
    perg_limpa: str,
    hist_raw: list[str],
    *,
    perg_raw: str | None = None,
) -> str | None:
    anos_extras = _anos_extras_blueprint(bp)
    permitir_manual_2024 = any(c.decisao == "documental" for c in bp.componentes)
    perg_verificar = _mascarar_anos_ancora_documental(bp, perg_raw) if perg_raw is not None else perg_limpa
    for txt in (perg_verificar, *hist_raw):
        if (
            validar_datas_texto_envelope(
                txt,
                bp.papel,
                anos_extras_permitidos=anos_extras,
                permitir_ano_manual_2024=permitir_manual_2024,
            )
            is not None
        ):
            return "VAZAMENTO_TEMPORAL_PAPEL"
    return None


def _checar_modo_relacao_implicita(bp: BlueprintExemploV7, perg_limpa: str) -> str | None:
    if bp.aridade < 2 or bp.modo_relacao != "implicita":
        return None
    norm = _normalizar_frase(perg_limpa)
    if any(_contem_frase(norm, _normalizar_frase(expr)) for expr in EXPRESSOES_CONECTIVO_EXPLICITO_PROIBIDAS_IMPLICITA):
        return "CONECTIVO_EXPLICITO_EM_IMPLICITA"
    return None


def _checar_evidencias_blueprint(ev_raw: Any, bp: BlueprintExemploV7) -> tuple[str | None, list[int]]:
    if not isinstance(ev_raw, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in ev_raw):
        return "EVIDENCIAS_TIPO_INVALIDO", []
    ancoras_bp = {
        int(c.slots["ancora_manual"]["idx_paragrafo"])
        for c in bp.componentes
        if c.decisao == "documental"
        and isinstance(c.slots.get("ancora_manual"), dict)
        and "idx_paragrafo" in c.slots["ancora_manual"]
    }
    if not ancoras_bp:
        return ("EVIDENCIAS_SEM_COMPONENTE_DOCUMENTAL", []) if ev_raw else (None, [])
    if set(ev_raw) != ancoras_bp:
        return "EVIDENCIA_FORA_BLUEPRINT", []
    return None, list(dict.fromkeys(ev_raw))


def _checar_evidencias_e_vazamento(
    resp: dict[str, Any],
    bp: BlueprintExemploV7,
    perg_raw: str,
    hist_raw: list[str],
) -> tuple[str | None, list[int]]:
    erro_ev, ev_cit = _checar_evidencias_blueprint(resp.get("evidencias_citadas", []), bp)
    if erro_ev is not None:
        return erro_ev, []
    locais_bp = tuple(
        str(c.slots["local"])
        for c in bp.componentes
        if isinstance(c.slots.get("local"), str) and str(c.slots["local"]).strip()
    )
    perg_limpa = _strip_marcadores_inline(perg_raw)
    if any(
        detectar_vazamento_local_texto(t, bp.papel, locais_permitidos=locais_bp) is not None
        for t in (perg_limpa, *hist_raw)
    ):
        return "VAZAMENTO_LEXICAL_PAPEL", []
    erro_temp = _checar_vazamento_temporal(bp, perg_limpa, hist_raw, perg_raw=perg_raw)
    if erro_temp is not None:
        return erro_temp, []
    erro_modo = _checar_modo_relacao_implicita(bp, perg_limpa)
    if erro_modo is not None:
        return erro_modo, []
    return None, ev_cit


_RE_MARCA_MASCARAMENTO_PII = re.compile(r"</?PII(?=[\s/>])[^<>]*>", re.IGNORECASE)
MOTIVO_MARCA_MASCARAMENTO_PII = "MARCA_MASCARAMENTO_PII"


def contem_marca_mascaramento_pii(pergunta: str, historico: list[str]) -> bool:
    return any(_RE_MARCA_MASCARAMENTO_PII.search(texto) for texto in (pergunta, *historico))


def _validar_estrutura_resposta_llm(
    resp: Any,
    bp: BlueprintExemploV7,
) -> tuple[str | None, list[str], list[int]]:
    if not isinstance(resp, dict):
        return "TIPO_RESPOSTA_INVALIDO", [], []
    perg_raw = resp.get("pergunta_marcada")
    if not isinstance(perg_raw, str):
        return "PERGUNTA_TIPO_INVALIDO", [], []
    if not perg_raw.strip():
        return "PERGUNTA_VAZIA", [], []
    escl = resp.get("esclarecimento")
    if escl is not None and not isinstance(escl, (str, dict)):
        return "ESCLARECIMENTO_TIPO_INVALIDO", [], []

    hist_raw = resp.get("historico", [])
    if not isinstance(hist_raw, list) or not all(isinstance(h, str) and bool(h.strip()) for h in hist_raw):
        return "HISTORICO_TIPO_INVALIDO", [], []
    if contem_marca_mascaramento_pii(perg_raw, hist_raw):
        return MOTIVO_MARCA_MASCARAMENTO_PII, [], []
    if bool(hist_raw) != bp.tem_historico:
        return "HISTORICO_INCOERENTE", [], []

    erro_ev, ev_cit = _checar_evidencias_e_vazamento(resp, bp, perg_raw, hist_raw)
    if erro_ev is not None:
        return erro_ev, [], []
    return None, [unicodedata.normalize("NFC", h) for h in hist_raw], ev_cit


# --------------------------------------------------------------------------------------
# Validações pós-alinhamento
# --------------------------------------------------------------------------------------


def _componentes_na_pergunta(anotacao: Any) -> list[tuple[str, int | None, int | None, str]]:
    saida: list[tuple[str, int | None, int | None, str]] = []
    for comp in anotacao.componentes:
        tr = getattr(comp, "trecho", None)
        fonte = getattr(tr, "fonte", "pergunta")
        if str(getattr(fonte, "value", fonte)) != "pergunta":
            continue
        saida.append((str(comp.id), getattr(tr, "inicio", None), getattr(tr, "fim", None), str(getattr(tr, "texto", ""))))
    return saida


def _checar_ordem_discurso(bp: BlueprintExemploV7, anotacao: Any) -> str | None:
    comps_p = _componentes_na_pergunta(anotacao)
    if len(comps_p) != len(bp.componentes) or any(ini is None for _c, ini, _f, _t in comps_p):
        return "ORDEM_DISCURSO_INCOERENTE"
    observada = [cid for cid, ini, _f, _t in sorted(comps_p, key=lambda t: int(t[1] or 0))]
    esperada = [c.id for c in sorted(bp.componentes, key=lambda c: c.ordem_discurso)]
    return None if observada == esperada else "ORDEM_DISCURSO_INCOERENTE"


def _intervalos_entre_componentes(anotacao: Any) -> list[str] | None:
    comps_p = _componentes_na_pergunta(anotacao)
    if len(comps_p) < 2 or any(ini is None or fim is None for _c, ini, fim, _t in comps_p):
        return None
    ordenados = sorted(comps_p, key=lambda t: int(t[1] or 0))
    pergunta = str(anotacao.entrada.pergunta)
    return [pergunta[int(ant[2] or 0) : int(prox[1] or 0)] for ant, prox in zip(ordenados, ordenados[1:], strict=False)]


def _checar_anafora_em_implicita(anotacao: Any, ids_dep: set[str]) -> str | None:
    for cid, _ini, _fim, txt in _componentes_na_pergunta(anotacao):
        if cid in ids_dep and not _RE_ANAFORA.search(_normalizar_frase(txt)):
            return "ANAFORA_AUSENTE_EM_DEPENDENTE"
    return None


def _janela_texto_dependente(
    ordenados: list[tuple[str, int | None, int | None, str]],
    idx_pos: int,
    pergunta: str,
    eh_ordem_reversa: bool,
) -> str:
    _cid, ini, fim, txt = ordenados[idx_pos]
    prev_fim = int(ordenados[idx_pos - 1][2] or 0) if idx_pos > 0 else 0
    partes = [pergunta[prev_fim : int(ini or 0)], txt]
    if eh_ordem_reversa and idx_pos + 1 < len(ordenados):
        next_ini = int(ordenados[idx_pos + 1][1] or len(pergunta))
        partes.append(pergunta[int(fim or 0) : next_ini])
    return _normalizar_frase(" ".join(partes))


def _checar_conectivo_explicito_dependentes(
    bp: BlueprintExemploV7,
    anotacao: Any,
    ids_dep: set[str],
) -> str | None:
    comps_p = _componentes_na_pergunta(anotacao)
    if any(ini is None or fim is None for _c, ini, fim, _t in comps_p):
        return "CONECTIVO_EXPLICITO_AUSENTE"
    ordenados = sorted(comps_p, key=lambda t: int(t[1] or 0))
    pergunta = str(anotacao.entrada.pergunta)
    vistos_dep: set[str] = set()
    for idx_pos, (cid, _ini, _fim, _txt) in enumerate(ordenados):
        if cid not in ids_dep:
            continue
        vistos_dep.add(cid)
        loc_norm = _janela_texto_dependente(ordenados, idx_pos, pergunta, bp.eh_ordem_reversa)
        if not any(r.search(loc_norm) for r in _RE_MARCADORES_DEPENDENCIA):
            return "CONECTIVO_EXPLICITO_AUSENTE"
    return None if vistos_dep == ids_dep else "CONECTIVO_EXPLICITO_AUSENTE"


def _checar_coordenacao_explicita_independentes(anotacao: Any) -> str | None:
    norm = _normalizar_frase(str(anotacao.entrada.pergunta))
    if any(r.search(norm) for r in _RE_MARCADORES_COORDENACAO_FORTES):
        return None
    for gap in _intervalos_entre_componentes(anotacao) or ():
        if not gap.strip():
            continue
        gap_norm = _normalizar_frase(gap)
        if any(r.search(gap_norm) for r in _RE_MARCADORES_COORDENACAO):
            return None
    return "CONECTIVO_EXPLICITO_AUSENTE"


def _checar_modo_relacao_estrutural(
    bp: BlueprintExemploV7,
    anotacao: Any,
    config: ConfigValidacaoRealizacao,
) -> str | None:
    if bp.aridade < 2 or bp.modo_relacao is None:
        return None
    ids_dep = {c.id for c in bp.componentes if c.depende_de}
    if bp.modo_relacao == "implicita":
        return _checar_anafora_em_implicita(anotacao, ids_dep) if config.checar_anafora_implicita else None
    if bp.modo_relacao == "explicita" and config.checar_modo_relacao_explicita:
        if ids_dep:
            return _checar_conectivo_explicito_dependentes(bp, anotacao, ids_dep)
        return _checar_coordenacao_explicita_independentes(anotacao)
    return None


def _texto_menciona_agravo(texto: str, aliases: tuple[str, ...], nome_agravo: str) -> bool:
    t_low = _sem_acentos_lower(texto)
    cands = [_sem_acentos_lower(al) for al in aliases]
    if nome_agravo == "COVID-19":
        cands.append("covid")
    if any(re.search(rf"\b{re.escape(al)}\b", t_low) for al in cands):
        return True
    if nome_agravo == "tuberculose pulmonar":
        return bool(_RE_TB_SIGLA_MAIUSCULA.search(texto) or _RE_TB_CONTEXTO_DOENCA.search(t_low))
    return False


def _texto_menciona_algum_agravo(texto: str) -> bool:
    return any(_texto_menciona_agravo(texto, p.aliases_busca, p.nome) for p in PERFIS_AGRAVOS)


def _escopo_componente(
    bp: BlueprintExemploV7,
    comp: Any,
    anotacao: Any,
    *,
    incluir_historico_em_multi: bool = True,
) -> tuple[str, str]:
    historico = [str(h) for h in anotacao.entrada.historico]
    if bp.aridade == 1:
        partes = [str(anotacao.entrada.pergunta), *historico]
    elif incluir_historico_em_multi and bp.tem_historico:
        partes = [str(comp.trecho.texto), *historico]
    else:
        partes = [str(comp.trecho.texto)]
    raw = " ".join(partes)
    return raw, _normalizar_frase(raw)


def _nomes_local_obrigatorios(slots: dict[str, Any]) -> tuple[list[list[str]], str | None]:
    local = str(slots.get("local", "")).strip()
    gran = slots.get("granularidade_local")
    uf_raw = str(slots.get("uf_local", "")).strip().upper()

    def _sem_uf(nome: str) -> str:
        return re.sub(r"/[A-Za-z]{2}$", "", nome.strip())

    m = re.match(r"(?i)^bairro\s+(.+?),\s*(?:em\s+)?(.+)$", local)
    if m and gran in (None, "bairro_municipio"):
        return [[_normalizar_frase(m.group(1))], [_normalizar_frase(_sem_uf(m.group(2)))]], None
    if re.match(r"(?i)^bairro\s+", local):
        return [[_normalizar_frase(re.sub(r"(?i)^bairro\s+", "", local))]], None
    if gran == "estado":
        m_uf_suf = re.search(r"/([A-Za-z]{2})$", local)
        uf_efetiva = (
            uf_raw
            if len(uf_raw) == 2 and uf_raw.isalpha()
            else (m_uf_suf.group(1).upper() if m_uf_suf else None)
        )
        return [[_normalizar_frase(_sem_uf(local))]], uf_efetiva
    return [[_normalizar_frase(_sem_uf(local))]], None


def _eh_pa_pronto_atendimento(texto: str, pos_uf: int) -> bool:
    janela = texto[max(0, pos_uf - 45) : pos_uf]
    return bool(_RE_PA_PRONTO_ATENDIMENTO.search(janela))


def _uf_guarda_falsa(uf_upper: str, raw: str, pos_uf: int) -> bool:
    if uf_upper == "MS":
        return eh_ms_institucional(raw, pos_uf)
    if uf_upper == "PA":
        return _eh_pa_pronto_atendimento(raw, pos_uf)
    return False


def _tem_uf_sigla_contexto(raw: str) -> bool:
    for m in _RE_UF_SIGLA_CONTEXTO.finditer(raw):
        uf = m.group(1)
        if not _uf_guarda_falsa(uf, raw, m.start(1)):
            return True
    return False


def _uf_presente_raw(uf_upper: str, raw: str) -> bool:
    pos_guard = r"(?!\s*[-/:]?\s*0*\d{1,2}\b)" if uf_upper == "SE" else ""
    uf_esc = re.escape(uf_upper)
    padrao_ctx = (
        rf"(?:(?<![A-Za-zÀ-ÿ])(?i:em|no|na|nos|nas|de|do|da|para|pra)\s+|/|\(|,\s*"
        rf"|\b(?i:estado)\s+(?:(?i:de|do|da)\s+)?|\b(?i:uf)\s+)"
        rf"({uf_esc})(?![A-Za-zÀ-ÿ0-9]){pos_guard}"
    )
    padrao_isolado = rf"(?<![A-Za-zÀ-ÿ0-9\-])({uf_esc})(?![A-Za-zÀ-ÿ0-9]){pos_guard}"
    for pat in (padrao_ctx, padrao_isolado):
        for m in re.finditer(pat, raw):
            if not _uf_guarda_falsa(uf_upper, raw, m.start(1)):
                return True
    return False


def _checar_local_presente(slots: dict[str, Any], raw: str, norm: str) -> bool:
    grupos, uf_sigla = _nomes_local_obrigatorios(slots)
    for idx_g, grupo in enumerate(grupos):
        if any(_contem_frase(norm, alt) for alt in grupo if alt):
            continue
        if idx_g == 0 and uf_sigla is not None and _uf_presente_raw(uf_sigla, raw):
            continue
        return False
    return True


def _checar_pistas_em_norm(mapa: dict[str, tuple[str, ...]], valor: str, norm: str) -> bool:
    pistas = mapa.get(_sem_acentos_lower(valor))
    return pistas is None or any(re.search(p, norm) for p in pistas)


def _checar_metarotulos_e_jargao(anotacao: Any) -> str | None:
    textos = [str(anotacao.entrada.pergunta), *(str(h) for h in anotacao.entrada.historico)]
    for txt in textos:
        if _RE_METAROTULO_OU_JARGAO_PROIBIDO.search(_normalizar_frase(txt)):
            return "METAROTULO_OU_JARGAO_PROIBIDO"
    return None


def _checar_substituicao_agravo_span(
    span_txt: str,
    ag_esp: str,
    *,
    agravos_permitidos_subgrupo: Collection[str] = (),
) -> str | None:
    perfil_esp = AGRAVOS_POR_NOME.get(ag_esp)
    if perfil_esp is None or _texto_menciona_agravo(span_txt, perfil_esp.aliases_busca, ag_esp):
        return None
    for p in PERFIS_AGRAVOS:
        if p.nome == ag_esp or p.nome in agravos_permitidos_subgrupo:
            continue
        if p.nome == "SRAG" and ag_esp in _AGRAVOS_RESPIRATORIOS_GRUPO:
            continue
        if _texto_menciona_agravo(span_txt, p.aliases_busca, p.nome):
            return "AGRAVO_DIVERGENTE_BLUEPRINT"
    return None


def _valor_slot_canonico(chave: str, slots: dict[str, Any]) -> str | None:
    if chave == "periodo":
        p_can = slots.get("periodo_canonico")
        if isinstance(p_can, dict) and p_can.get("inicio") and p_can.get("fim"):
            return f"{p_can['inicio']}..{p_can['fim']}"
        val = slots.get("periodo")
        return _normalizar_frase(str(val)) if isinstance(val, str) and val.strip() else None
    val = slots.get(chave)
    return _normalizar_frase(str(val)) if isinstance(val, str) and val.strip() else None


def _ancestrais_componente(bp: BlueprintExemploV7, comp: Any) -> set[str]:
    mapa_bp = {c.id: c for c in bp.componentes}
    comp_bp = mapa_bp.get(getattr(comp, "id", None))
    visitados: set[str] = set()
    fila = list(getattr(comp_bp, "depende_de", ()) or getattr(comp, "depende_de", ()) or ())
    while fila:
        dep_id = fila.pop(0)
        if dep_id in visitados:
            continue
        visitados.add(dep_id)
        anc = mapa_bp.get(dep_id)
        if anc is not None:
            for p_dep in getattr(anc, "depende_de", ()) or ():
                if p_dep not in visitados:
                    fila.append(p_dep)
    return visitados


def _slots_herdados_componente(bp: BlueprintExemploV7, comp: Any) -> set[str]:
    mapa_bp = {c.id: c for c in bp.componentes}
    slots_filho = mapa_bp[comp.id].slots if getattr(comp, "id", None) in mapa_bp else getattr(comp, "slots", {})
    anc_vals: dict[str, set[str]] = {"agravo": set(), "local": set(), "periodo": set(), "subgrupo": set()}
    for dep_id in _ancestrais_componente(bp, comp):
        anc = mapa_bp.get(dep_id)
        if anc is None:
            continue
        aslots = anc.slots
        for k in anc_vals:
            v_anc = _valor_slot_canonico(k, aslots)
            if v_anc is not None:
                anc_vals[k].add(v_anc)

    slots_herdados: set[str] = set()
    for k, valores_anc in anc_vals.items():
        if not valores_anc:
            continue
        v_filho = _valor_slot_canonico(k, slots_filho)
        if v_filho is None or v_filho in valores_anc:
            slots_herdados.add(k)
    return slots_herdados


def _mes_presente_no_texto(mes: int, raw: str, norm: str) -> bool:
    nome, abrev = _MESES_NOMES_NORM[mes - 1]
    if re.search(rf"\b(?:{nome}|{abrev})\b", norm):
        return True
    return bool(
        re.search(rf"(?:^|[\s(])0?{mes}[/-]20\d{{2}}\b", raw)
        or re.search(rf"(?<![/-])\b(?:0?[1-9]|[12]\d|3[01])[/-]0?{mes}(?:[/-]\d{{2,4}}|\b)(?![/-]\d)", raw),
    )


def _checar_se_faixa_slot(p_txt_norm: str, norm: str) -> bool:
    semanas_esp = {int(g) for m in _RE_SE_NUMEROS.finditer(p_txt_norm) for g in m.groups() if g is not None}
    if not semanas_esp:
        return False
    semanas_obs = {int(g) for m in _RE_SE_NUMEROS.finditer(norm) for g in m.groups() if g is not None}
    return semanas_esp.issubset(semanas_obs)


def _checar_trim_sem_slot(p_txt_norm: str, norm: str) -> bool:
    eh_sem = bool(re.search(r"\b(?:semestres?|sem)\b", p_txt_norm))
    if eh_sem:
        if not re.search(r"\b(?:semestres?|(?:1o?|2o?|primeiro|segundo)\s+sem)\b", norm):
            return False
    elif not re.search(r"\b(?:trimestres?|trim|tri|q[1-4])\b", norm):
        return False
    m_ord = re.search(r"\b(1o?|2o?|3o?|4o?|primeiro|segundo|terceiro|quarto|q[1-4])\b", p_txt_norm)
    if not m_ord:
        return False
    ord_n = _MAPA_ORDINAIS_NORMA.get(m_ord.group(1))
    if ord_n is None or (eh_sem and ord_n > 2):
        return False
    uni_re = r"(?:semestres?|sem)" if eh_sem else r"(?:trimestres?|trim|tri)"
    toks_ord = "|".join(re.escape(t) for t in _ORDINAIS_TEXTO[ord_n] if not t.startswith("q"))
    padrao_ord = (
        rf"\b(?:{toks_ord})\s+{uni_re}\b"
        rf"|\b(?:{toks_ord})\s*(?:a|e|ate)\s*(?:[1-4]o?|primeiro|segundo|terceiro|quarto)\s+{uni_re}\b"
        rf"|\b(?:[1-4]o?|primeiro|segundo|terceiro|quarto)\s*(?:a|e|ate)\s*(?:{toks_ord})\s+{uni_re}\b"
    )
    if not eh_sem:
        padrao_ord += rf"|\bq{ord_n}\b"
    return bool(re.search(padrao_ord, norm))


def _dia_mes_presente(dia: int, mes: int, raw: str, norm: str) -> bool:
    nome, abrev = _MESES_NOMES_NORM[mes - 1]
    if re.search(rf"(?<![/-])\b0*{dia}[/-]0*{mes}(?:[/-]\d{{2,4}}|\b)(?![/-]\d)", raw):
        return True
    return bool(re.search(rf"\b0*{dia}\s+(?:de\s+)?(?:{nome}|{abrev})\b", norm))


def _periodo_compativel_com_slot(p_can: dict[str, Any], raw: str, norm: str) -> bool:
    fmt = str(p_can.get("formato", ""))
    if fmt == "relativo":
        return bool(_RE_PERIODO_RELATIVO_CLAR.search(norm) or re.search(r"\b(?:mes anterior|ano anterior|ultim[oa]s?|passad[oa])\b", norm))
    try:
        ini = date.fromisoformat(str(p_can["inicio"]))
        fim = date.fromisoformat(str(p_can["fim"]))
    except (KeyError, TypeError, ValueError):
        return True
    anos_aceitos = {str(ini.year), str(fim.year)}
    if not any(re.search(rf"\b{a}\b", norm) for a in anos_aceitos):
        return False
    p_txt_norm = _normalizar_frase(str(p_can.get("texto", "")))
    if fmt == "se_faixa":
        return _checar_se_faixa_slot(p_txt_norm, norm)
    if fmt == "trimestre_semestre":
        return _checar_trim_sem_slot(p_txt_norm, norm)
    if fmt == "mes_isolado":
        return _mes_presente_no_texto(ini.month, raw, norm)
    if fmt == "faixa_meses":
        return _mes_presente_no_texto(ini.month, raw, norm) and _mes_presente_no_texto(fim.month, raw, norm)
    if fmt == "dd_mm":
        if ini.month == fim.month:
            nome, abrev = _MESES_NOMES_NORM[ini.month - 1]
            faixa_txt = rf"\b0*{ini.day}\s+(?:a|e|ate)\s+0*{fim.day}(?:\s+(?:de\s+)?(?:{nome}|{abrev})|[/-]0*{ini.month})\b"
            if re.search(faixa_txt, norm) or re.search(
                rf"\b0*{ini.day}[ºo°]?\s*(?:a|e|ate|-|–)\s*0*{fim.day}[/-]0*{ini.month}\b",
                raw,
            ):
                return True
        return _dia_mes_presente(ini.day, ini.month, raw, norm) and _dia_mes_presente(fim.day, fim.month, raw, norm)
    return True


def _componente_dep_introduz_slot(
    chave: str,
    slots: dict[str, Any],
    c_dep_bp: Any,
    txt_dep: str,
    norm_dep: str,
) -> bool:
    if chave == "agravo":
        ag_esp = str(slots.get("agravo", ""))
        perfil_esp = AGRAVOS_POR_NOME.get(ag_esp)
        return perfil_esp is not None and _texto_menciona_agravo(txt_dep, perfil_esp.aliases_busca, ag_esp)
    if chave == "local":
        return _checar_local_presente(c_dep_bp.slots, txt_dep, norm_dep)
    if chave == "periodo":
        if not _tem_mencao_temporal(txt_dep, norm_dep):
            return False
        p_can_dep = c_dep_bp.slots.get("periodo_canonico")
        return not isinstance(p_can_dep, dict) or _periodo_compativel_com_slot(p_can_dep, txt_dep, norm_dep)
    if chave == "subgrupo":
        return _checar_pistas_em_norm(_PISTAS_SUBGRUPO, str(slots.get("subgrupo", "")), norm_dep)
    return False


def _slot_ja_introduzido_catafora_reversa(
    bp: BlueprintExemploV7,
    comp: Any,
    chave: str,
    slots: dict[str, Any],
    anotacao: Any,
) -> bool:
    if bp is None or anotacao is None or not getattr(bp, "eh_ordem_reversa", False):
        return False
    val_comp = _valor_slot_canonico(chave, slots)
    if val_comp is None:
        return False
    comp_bp = {c.id: c for c in bp.componentes}.get(comp.id)
    if comp_bp is None:
        return False
    mapa_anot = {c.id: c for c in getattr(anotacao, "componentes", ()) or ()}
    for c_dep_bp in bp.componentes:
        if comp.id not in c_dep_bp.depende_de or c_dep_bp.ordem_discurso >= comp_bp.ordem_discurso:
            continue
        if _valor_slot_canonico(chave, c_dep_bp.slots) != val_comp:
            continue
        c_dep_anot = mapa_anot.get(c_dep_bp.id)
        if c_dep_anot is None:
            continue
        txt_dep = str(c_dep_anot.trecho.texto)
        if _componente_dep_introduz_slot(chave, slots, c_dep_bp, txt_dep, _normalizar_frase(txt_dep)):
            return True
    return False


def _agravo_ja_introduzido_catafora_reversa(
    bp: BlueprintExemploV7,
    comp: Any,
    ag_esp: str,
    anotacao: Any,
) -> bool:
    return _slot_ja_introduzido_catafora_reversa(bp, comp, "agravo", {"agravo": ag_esp}, anotacao)


def _metrica_herdada_com_anafora(
    bp: BlueprintExemploV7,
    comp: Any,
    slots: dict[str, Any],
    norm: str,
) -> bool:
    v_filho = _valor_slot_canonico("metrica", slots)
    if v_filho is None or not _RE_ANAFORA_METRICA.search(norm):
        return False
    mapa_bp = {c.id: c for c in bp.componentes}
    for dep_id in _ancestrais_componente(bp, comp):
        anc = mapa_bp.get(dep_id)
        if anc is not None and _valor_slot_canonico("metrica", anc.slots) == v_filho:
            return True
    return False


def _checar_agravo_e_metrica_executar(
    bp: BlueprintExemploV7,
    comp: Any,
    slots: dict[str, Any],
    anotacao: Any,
    verificar: set[str],
    raw: str,
    norm: str,
) -> str | None:
    if "agravo" in verificar:
        ag = str(slots.get("agravo", ""))
        perfil = AGRAVOS_POR_NOME.get(ag)
        if (
            perfil is not None
            and not _texto_menciona_agravo(raw, perfil.aliases_busca, ag)
            and not _slot_ja_introduzido_catafora_reversa(bp, comp, "agravo", slots, anotacao)
        ):
            return "SLOT_OBRIGATORIO_AUSENTE_TEXTO"
    if (
        "metrica" in verificar
        and slots.get("metrica")
        and not _checar_pistas_em_norm(_PISTAS_METRICA, str(slots["metrica"]), norm)
        and not _metrica_herdada_com_anafora(bp, comp, slots, norm)
    ):
        return "SLOT_METRICA_AUSENTE_TEXTO"
    return None


def _checar_periodo_executar(
    bp: BlueprintExemploV7,
    comp: Any,
    slots: dict[str, Any],
    config: ConfigValidacaoRealizacao,
    anotacao: Any,
    verificar: set[str],
    slots_herdados: set[str],
    raw: str,
    norm: str,
) -> str | None:
    if (
        "periodo" in verificar
        and (slots.get("periodo") or slots.get("periodo_canonico"))
        and not _tem_mencao_temporal(raw, norm)
        and not _slot_ja_introduzido_catafora_reversa(bp, comp, "periodo", slots, anotacao)
    ):
        return "SLOT_PERIODO_AUSENTE_TEXTO"
    if (
        config.checar_fidelidade_periodo
        and "periodo" not in slots_herdados
        and isinstance(slots.get("periodo_canonico"), dict)
        and not _periodo_compativel_com_slot(slots["periodo_canonico"], raw, norm)
        and not _slot_ja_introduzido_catafora_reversa(bp, comp, "periodo", slots, anotacao)
    ):
        return "SLOT_PERIODO_DIVERGENTE_BLUEPRINT"
    return None


def _checar_local_e_subgrupo_executar(
    bp: BlueprintExemploV7,
    comp: Any,
    slots: dict[str, Any],
    anotacao: Any,
    verificar: set[str],
    raw: str,
    norm: str,
) -> str | None:
    if (
        "local" in verificar
        and slots.get("local")
        and not _checar_local_presente(slots, raw, norm)
        and not _slot_ja_introduzido_catafora_reversa(bp, comp, "local", slots, anotacao)
    ):
        return "SLOT_LOCAL_AUSENTE_TEXTO"
    if (
        "subgrupo" in verificar
        and slots.get("subgrupo")
        and not _checar_pistas_em_norm(_PISTAS_SUBGRUPO, str(slots["subgrupo"]), norm)
        and not _slot_ja_introduzido_catafora_reversa(bp, comp, "subgrupo", slots, anotacao)
    ):
        return "SLOT_SUBGRUPO_AUSENTE_TEXTO"
    return None


def _checar_executar(
    bp: BlueprintExemploV7,
    comp: Any,
    slots: dict[str, Any],
    config: ConfigValidacaoRealizacao,
    anotacao: Any,
) -> str | None:
    obrig = set(config.slots_presenca_obrigatoria)
    slots_herdados = _slots_herdados_componente(bp, comp)
    verificar = ({"metrica"} | ({"agravo", "periodo", "local", "subgrupo"} - slots_herdados)) & obrig
    raw, norm = _escopo_componente(bp, comp, anotacao)

    return (
        _checar_agravo_e_metrica_executar(bp, comp, slots, anotacao, verificar, raw, norm)
        or _checar_periodo_executar(bp, comp, slots, config, anotacao, verificar, slots_herdados, raw, norm)
        or _checar_local_e_subgrupo_executar(bp, comp, slots, anotacao, verificar, raw, norm)
    )


_MOTIVOS_REFERENTE_SEM_ANCORA = frozenset({
    "referente_local_sem_ancora",
    "referente_agravo_sem_ancora",
    "referente_periodo_sem_ancora",
})


def _checar_clarificar_ausencia(
    bp: BlueprintExemploV7,
    comp: Any,
    slots: dict[str, Any],
    config: ConfigValidacaoRealizacao,
    anotacao: Any,
) -> str | None:
    slot_aus = str(slots.get("slot_ausente_ou_ambiguo", ""))
    if slot_aus not in config.slots_ausencia_clarificar:
        return None
    mot_amb = str(slots.get("motivo_ambiguo", ""))
    permite_outro_dono = bp.aridade > 1 and mot_amb not in _MOTIVOS_REFERENTE_SEM_ANCORA
    ancestrais = _ancestrais_componente(bp, comp) if permite_outro_dono else set()
    outro_dono_historico = permite_outro_dono and any(
        other.id != comp.id
        and other.id not in ancestrais
        and bool(getattr(other, "slots", {}).get(slot_aus))
        for other in bp.componentes
    )
    raw, norm = _escopo_componente(
        bp, comp, anotacao, incluir_historico_em_multi=not outro_dono_historico,
    )
    if slot_aus == "periodo" and slots.get("subgrupo"):
        sub_str = str(slots["subgrupo"]).strip()
        if sub_str:
            raw = re.sub(re.escape(sub_str), " ", raw, flags=re.IGNORECASE)
            sub_norm = _normalizar_frase(sub_str)
            if sub_norm:
                norm = norm.replace(sub_norm, " ")
    raw_sem_gest = re.sub(
        r"\bgestantes?\s+(?:no|do|de|em)\s+(?:[1-3][ºo°]?|primeiro|segundo|terceiro)\s+(?:trimestres?|trim)\b",
        " ",
        raw,
        flags=re.IGNORECASE,
    )
    norm_sem_gest = re.sub(
        r"\bgestantes?\s+(?:no|do|de|em)\s+(?:[1-3][o]?|primeiro|segundo|terceiro)\s+(?:trimestres?|trim)\b",
        " ",
        norm,
    )
    checagens = {
        "periodo": lambda: _periodo_explicito(raw_sem_gest, norm_sem_gest),
        "agravo": lambda: _texto_menciona_algum_agravo(raw),
        "local": lambda: bool(
            _RE_ESTADO_NOME.search(norm)
            or _tem_uf_sigla_contexto(raw)
            or _RE_PARA_ESTADO.search(raw)
            or detectar_qualquer_local_texto(raw) is not None
        ),
        "metrica": lambda: bool(_RE_METRICA_FORTE.search(norm)),
        "subgrupo": lambda: bool(_RE_SUBGRUPO_FORTE.search(norm)),
    }
    fn = checagens.get(slot_aus)
    return "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR" if (fn is not None and fn()) else None


def _checar_fidelidade_agravo_componente(
    bp: BlueprintExemploV7,
    comp: Any,
    slots: dict[str, Any],
    herdados: set[str],
    anotacao: Any,
) -> str | None:
    if comp.decisao == "documental" or not slots.get("agravo"):
        return None
    if comp.decisao == "clarificar" and slots.get("slot_ausente_ou_ambiguo") == "agravo":
        return None
    ag_esp = str(slots["agravo"])
    subgrupo_txt = str(slots.get("subgrupo", ""))
    agravos_subgrupo = (
        {p.nome for p in PERFIS_AGRAVOS if _texto_menciona_agravo(subgrupo_txt, p.aliases_busca, p.nome)}
        if subgrupo_txt
        else set()
    )
    err_sub = _checar_substituicao_agravo_span(
        str(comp.trecho.texto),
        ag_esp,
        agravos_permitidos_subgrupo=agravos_subgrupo,
    )
    if err_sub is not None:
        return err_sub
    dec_norm = "nao_respondível" if comp.decisao == "nao_respondivel" else comp.decisao
    if dec_norm in {"clarificar", "nao_respondível", "fora_escopo"} and "agravo" not in herdados:
        perfil_esp = AGRAVOS_POR_NOME.get(ag_esp)
        raw, _ = _escopo_componente(bp, comp, anotacao)
        if (
            perfil_esp is not None
            and not _texto_menciona_agravo(raw, perfil_esp.aliases_busca, ag_esp)
            and not _slot_ja_introduzido_catafora_reversa(bp, comp, "agravo", slots, anotacao)
        ):
            return "SLOT_OBRIGATORIO_AUSENTE_TEXTO"
    return None


def _checar_clarificar_componente(
    bp: BlueprintExemploV7,
    comp: Any,
    slots: dict[str, Any],
    herdados: set[str],
    config: ConfigValidacaoRealizacao,
    anotacao: Any,
) -> str | None:
    tipo_amb = slots.get("tipo_ambiguidade")
    mot_amb = slots.get("motivo_ambiguo")
    checar_aus = tipo_amb == "ausencia_slot" or mot_amb in {
        "localidade_ambigua",
        "referente_local_sem_ancora",
        "referente_agravo_sem_ancora",
        "referente_periodo_sem_ancora",
    }
    if config.checar_ausencia_slots_clarificar and checar_aus:
        erro = _checar_clarificar_ausencia(bp, comp, slots, config, anotacao)
        if erro is not None:
            return erro
    if (
        config.checar_fidelidade_periodo
        and slots.get("slot_ausente_ou_ambiguo") != "periodo"
        and "periodo" not in herdados
        and isinstance(slots.get("periodo_canonico"), dict)
    ):
        raw_c, norm_c = _escopo_componente(bp, comp, anotacao)
        if (
            not _periodo_compativel_com_slot(slots["periodo_canonico"], raw_c, norm_c)
            and not _slot_ja_introduzido_catafora_reversa(bp, comp, "periodo", slots, anotacao)
        ):
            return "SLOT_PERIODO_DIVERGENTE_BLUEPRINT"
    return None


def _checar_slots_pos_llm(
    bp: BlueprintExemploV7,
    anotacao: Any,
    config: ConfigValidacaoRealizacao = CONFIG_VALIDACAO_PADRAO,
) -> str | None:
    slots_por_id = {c.id: c.slots for c in bp.componentes}
    for comp in anotacao.componentes:
        slots = slots_por_id.get(comp.id, {})
        herdados = _slots_herdados_componente(bp, comp)
        if config.checar_fidelidade_agravo_nao_executar:
            err_ag = _checar_fidelidade_agravo_componente(bp, comp, slots, herdados, anotacao)
            if err_ag is not None:
                return err_ag
        if comp.decisao == "executar" and config.checar_presenca_slots_executar:
            erro = _checar_executar(bp, comp, slots, config, anotacao)
            if erro is not None:
                return erro
        elif comp.decisao == "clarificar":
            erro_clar = _checar_clarificar_componente(bp, comp, slots, herdados, config, anotacao)
            if erro_clar is not None:
                return erro_clar
    return None


def _checar_pos_alinhamento(bp: BlueprintExemploV7, anotacao: Any, config: ConfigValidacaoRealizacao) -> str | None:
    if config.checar_ordem_discurso:
        erro = _checar_ordem_discurso(bp, anotacao)
        if erro is not None:
            return erro
    if config.checar_metarotulos_e_jargao:
        erro_meta = _checar_metarotulos_e_jargao(anotacao)
        if erro_meta is not None:
            return erro_meta
    erro_modo = _checar_modo_relacao_estrutural(bp, anotacao, config)
    if erro_modo is not None:
        return erro_modo
    return _checar_slots_pos_llm(bp, anotacao, config)


# --------------------------------------------------------------------------------------
# Telemetria
# --------------------------------------------------------------------------------------


def _montar_telemetria_estilo(
    totais: Counter[str],
    rejeicoes: Counter[str],
    motivos: dict[str, Counter[str]],
    *,
    orfaos: Counter[str],
    ausentes: list[str],
    duplicados: list[str],
    desconhecidos: list[str],
    n_min_alerta: int = 30,
) -> dict[str, Any]:
    estilos_ativos = [est for est in ESTILOS_SUPERFICIE if totais.get(est, 0) > 0]
    rej_q = {est: max(0, rejeicoes.get(est, 0) - orfaos.get(est, 0)) for est in estilos_ativos}
    taxas_brutas = {est: rej_q[est] / totais[est] for est in estilos_ativos}
    taxas_suaves = {est: (rej_q[est] + 0.5) / (totais[est] + 1.0) for est in estilos_ativos}
    razao = (max(taxas_suaves.values()) / min(taxas_suaves.values())) if len(taxas_suaves) >= 2 else 1.0
    n_min_obs = min((totais[est] for est in estilos_ativos), default=0)
    return {
        "totais": {est: totais[est] for est in estilos_ativos},
        "rejeicoes": {est: rejeicoes.get(est, 0) for est in estilos_ativos},
        "rejeicoes_qualidade": rej_q,
        "orfaos_par": {est: orfaos.get(est, 0) for est in estilos_ativos},
        "taxas_rejeicao": taxas_brutas,
        "taxas_suavizadas": taxas_suaves,
        "razao_max_min_estilo": razao,
        "n_min_observado_por_estilo": n_min_obs,
        "alerta_vies_sobrevivencia": bool(n_min_obs >= n_min_alerta and razao > 3.0),
        "ausentes": ausentes,
        "duplicados": duplicados,
        "desconhecidos": desconhecidos,
        "motivos_por_estilo": {k: dict(v) for k, v in motivos.items()},
    }


def acumular_telemetria_estilo(
    telemetrias: list[dict[str, Any]],
    *,
    n_min_alerta: int = 30,
) -> dict[str, Any]:
    """Consolida telemetria entre lotes distintos."""
    totais: Counter[str] = Counter()
    rejeicoes: Counter[str] = Counter()
    orfaos: Counter[str] = Counter()
    motivos: dict[str, Counter[str]] = defaultdict(Counter)
    ausentes: list[str] = []
    duplicados: list[str] = []
    desconhecidos: list[str] = []
    for tel in telemetrias:
        totais.update(tel.get("totais", {}))
        rejeicoes.update(tel.get("rejeicoes", {}))
        orfaos.update(tel.get("orfaos_par", {}))
        for est, cnt in tel.get("motivos_por_estilo", {}).items():
            motivos[est].update(cnt)
        ausentes.extend(tel.get("ausentes", []))
        duplicados.extend(tel.get("duplicados", []))
        desconhecidos.extend(tel.get("desconhecidos", []))
    return _montar_telemetria_estilo(
        totais,
        rejeicoes,
        motivos,
        orfaos=orfaos,
        ausentes=ausentes,
        duplicados=duplicados,
        desconhecidos=desconhecidos,
        n_min_alerta=n_min_alerta,
    )


# --------------------------------------------------------------------------------------
# Processamento de respostas
# --------------------------------------------------------------------------------------


def _processar_item_unico(
    resp: Any,
    bp: BlueprintExemploV7,
    *,
    config: ConfigValidacaoRealizacao = CONFIG_VALIDACAO_PADRAO,
    model_id: str | None = None,
    prompt_hash: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    erro_pre, hist_norm, ev_cit = _validar_estrutura_resposta_llm(resp, bp)
    if erro_pre is not None:
        return None, erro_pre
    specs = [
        SpecComponenteBlueprint(id=c.id, decisao=c.decisao, depende_de=tuple(c.depende_de))
        for c in bp.componentes
    ]
    perg_nfc = unicodedata.normalize("NFC", str(resp["pergunta_marcada"]))
    res: ResultadoAlinhamentoV7 = alinhar_marcadores_inline(
        item_id=f"v7_{bp.blueprint_id}",
        familia_id=bp.familia_id,
        pergunta_marcada=perg_nfc,
        especificacoes=specs,
        historico_marcado=hist_norm,
        esclarecimento=resp.get("esclarecimento"),
        exigir_nfc_entrada=False,
    )
    if not res.aprovado or res.anotacao is None:
        return None, (res.motivo_rejeicao.value if res.motivo_rejeicao is not None else "ALINHAMENTO_FALHOU")
    erro_pos = _checar_pos_alinhamento(bp, res.anotacao, config)
    if erro_pos is not None:
        return None, erro_pos
    registro: dict[str, Any] = {
        "blueprint_id": bp.blueprint_id,
        "spec_hash": bp.spec_hash(),
        "prompt_hash": prompt_hash or calcular_prompt_hash_instrucoes(),
        "model_id": model_id or DEFAULT_MODEL_ID,
        "papel": bp.papel,
        "estilo": bp.estilo,
        "canal": bp.canal,
        "modo_relacao": bp.modo_relacao,
        "raiz_id": bp.raiz_id,
        "template_id": bp.template_id,
        "cenario_canonico_id": bp.cenario_canonico_id,
        "origem_dado": bp.origem_dado,
        "par_minimo_id": bp.par_minimo_id,
        "pergunta_marcada": perg_nfc,
        "historico": hist_norm,
        "evidencias_citadas": ev_cit,
        "anotacao": res.anotacao.model_dump(mode="json"),
    }
    if resp.get("esclarecimento") is not None:
        registro["esclarecimento"] = resp["esclarecimento"]
    return registro, None


def _avaliar_primeira_valida(
    candidatas: list[Any],
    bp: BlueprintExemploV7,
    *,
    config: ConfigValidacaoRealizacao,
    model_id: str | None,
    prompt_hash: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    primeiro_motivo: str | None = None
    for resp in candidatas:
        reg, motivo = _processar_item_unico(resp, bp, config=config, model_id=model_id, prompt_hash=prompt_hash)
        if reg is not None:
            return reg, None
        primeiro_motivo = primeiro_motivo or motivo or "ERRO"
    return None, primeiro_motivo or "ERRO"


def _filtrar_pares_completos_lote(
    aprovados_parciais: list[dict[str, Any]],
    escopo: dict[str, BlueprintExemploV7],
    rejeicoes: Counter[str],
    orfaos: Counter[str],
    motivos: dict[str, Counter[str]],
    *,
    ja_aprovados_pares: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    esperados = Counter(bp.par_minimo_id for bp in escopo.values() if bp.par_minimo_id is not None)
    contagem_pares = Counter(r["par_minimo_id"] for r in aprovados_parciais if r["par_minimo_id"] is not None)
    ja_ok = set(ja_aprovados_pares) if ja_aprovados_pares is not None else set()
    aprovados: list[dict[str, Any]] = []
    for r in aprovados_parciais:
        pid = r["par_minimo_id"]
        if pid is not None and pid not in ja_ok and contagem_pares[pid] < max(2, esperados[pid]):
            rejeicoes[r["estilo"]] += 1
            orfaos[r["estilo"]] += 1
            motivos[r["estilo"]]["PAR_MINIMO_INCOMPLETO"] += 1
            continue
        aprovados.append(r)
    return aprovados


def processar_respostas_lote(
    respostas: list[dict[str, Any]],
    *,
    mapa_blueprints: dict[str, BlueprintExemploV7],
    config: ConfigValidacaoRealizacao = CONFIG_VALIDACAO_PADRAO,
    model_id: str | None = None,
    prompt_hash: str | None = None,
    ids_esperados: Collection[str] | None = None,
    ja_aprovados_pares: Collection[str] | None = None,
) -> dict[str, Any]:
    """Valida respostas inline, descarta pares mínimos incompletos e consolida telemetria."""
    ids_set = set(ids_esperados) if ids_esperados is not None else None
    escopo = {bid: bp for bid, bp in mapa_blueprints.items() if ids_set is None or bid in ids_set}
    totais: Counter[str] = Counter(bp.estilo for bp in escopo.values())
    rejeicoes: Counter[str] = Counter()
    orfaos: Counter[str] = Counter()
    motivos: dict[str, Counter[str]] = defaultdict(Counter)
    desconhecidos: list[str] = []

    respostas_por_id: dict[str, list[Any]] = defaultdict(list)
    for resp in respostas:
        bid = str(resp.get("blueprint_id", "")) if isinstance(resp, dict) else ""
        if bid not in escopo:
            desconhecidos.append(bid)
            continue
        respostas_por_id[bid].append(resp)
    duplicados = sorted(b for b, rs in respostas_por_id.items() if len(rs) > 1)

    aprovados_parciais: list[dict[str, Any]] = []
    ausentes: list[str] = []
    for bid, bp in escopo.items():
        candidatas = respostas_por_id.get(bid)
        if not candidatas:
            ausentes.append(bid)
            rejeicoes[bp.estilo] += 1
            motivos[bp.estilo]["RESPOSTA_AUSENTE"] += 1
            continue
        reg, motivo = _avaliar_primeira_valida(
            candidatas, bp, config=config, model_id=model_id, prompt_hash=prompt_hash,
        )
        if reg is None:
            rejeicoes[bp.estilo] += 1
            motivos[bp.estilo][motivo or "ERRO"] += 1
        else:
            aprovados_parciais.append(reg)

    aprovados = _filtrar_pares_completos_lote(
        aprovados_parciais,
        escopo,
        rejeicoes,
        orfaos,
        motivos,
        ja_aprovados_pares=ja_aprovados_pares,
    )
    aberturas = extrair_aberturas_proibidas([a["anotacao"]["entrada"]["pergunta"] for a in aprovados])
    telemetria = _montar_telemetria_estilo(
        totais,
        rejeicoes,
        motivos,
        orfaos=orfaos,
        ausentes=sorted(ausentes),
        duplicados=duplicados,
        desconhecidos=desconhecidos,
    )
    return {
        "aprovados": aprovados,
        "telemetria_estilo": telemetria,
        "aberturas_proibidas_sugeridas": aberturas,
    }
