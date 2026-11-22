"""Calendário canônico CDC MMWR, envelopes temporais disjuntos e validação pós-LLM (ADR-007 v1.1.7)."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta
import random
import re
import unicodedata


def inicio_ano_epidemiologico(ano: int) -> date:
    """Retorna o domingo inicial da SE 01 do ano epidemiológico CDC MMWR."""
    jan4 = date(ano, 1, 4)
    return jan4 - timedelta(days=(jan4.weekday() + 1) % 7)


def semanas_no_ano_epidemiologico(ano: int) -> int:
    """Calcula a quantidade total de semanas epidemiológicas (52 ou 53) de ``ano``."""
    return (inicio_ano_epidemiologico(ano + 1) - inicio_ano_epidemiologico(ano)).days // 7


@dataclass(frozen=True, order=True)
class SemanaEpidemiologica:
    """Representação compatível com ``epiweeks.Week(..., system='cdc')`` em stdlib."""

    year: int
    week: int

    def __post_init__(self) -> None:
        max_sem = semanas_no_ano_epidemiologico(self.year)
        if self.week < 1 or self.week > max_sem:
            raise ValueError(f"semana epidemiológica inválida: {self.year}W{self.week:02d} (máx={max_sem})")

    def startdate(self) -> date:
        """Retorna o domingo inicial da semana epidemiológica."""
        return inicio_ano_epidemiologico(self.year) + timedelta(weeks=self.week - 1)

    def enddate(self) -> date:
        """Retorna o sábado final da semana epidemiológica."""
        return self.startdate() + timedelta(days=6)

    @classmethod
    def fromdate(cls, data: date) -> SemanaEpidemiologica:
        """Converte uma data civil na ``SemanaEpidemiologica`` CDC MMWR correspondente."""
        if data >= inicio_ano_epidemiologico(data.year + 1):
            ano_epi = data.year + 1
        elif data >= inicio_ano_epidemiologico(data.year):
            ano_epi = data.year
        else:
            ano_epi = data.year - 1
        inicio = inicio_ano_epidemiologico(ano_epi)
        semana = ((data - inicio).days // 7) + 1
        return cls(year=ano_epi, week=semana)


Week = SemanaEpidemiologica


@dataclass(frozen=True)
class EnvelopeTemporalPapel:
    """Janela temporal fechada e ``data_referencia`` (DCT) exclusiva de um papel."""

    papel: str
    inicio: date
    fim: date
    data_referencia: date

    def __post_init__(self) -> None:
        if self.inicio > self.fim:
            raise ValueError(f"envelope invertido em {self.papel}")
        if not (self.inicio <= self.data_referencia <= self.fim):
            raise ValueError(f"data_referencia fora do envelope em {self.papel}")


ENVELOPES_TEMPORAIS_POR_PAPEL: dict[str, EnvelopeTemporalPapel] = {
    "dev_cal_limiares": EnvelopeTemporalPapel(
        papel="dev_cal_limiares",
        inicio=date(2020, 2, 2),
        fim=date(2020, 12, 19),
        data_referencia=date(2020, 12, 19),
    ),
    "treino": EnvelopeTemporalPapel(
        papel="treino",
        inicio=date(2021, 1, 10),
        fim=date(2023, 6, 24),
        data_referencia=date(2023, 6, 24),
    ),
    "dev_interno": EnvelopeTemporalPapel(
        papel="dev_interno",
        inicio=date(2023, 7, 9),
        fim=date(2024, 3, 23),
        data_referencia=date(2024, 3, 23),
    ),
    "dev_calibracao": EnvelopeTemporalPapel(
        papel="dev_calibracao",
        inicio=date(2024, 4, 7),
        fim=date(2024, 12, 21),
        data_referencia=date(2024, 12, 21),
    ),
    "reserva_confirmatoria": EnvelopeTemporalPapel(
        papel="reserva_confirmatoria",
        inicio=date(2025, 1, 5),
        fim=date(2025, 9, 20),
        data_referencia=date(2025, 9, 20),
    ),
    "holdout_externo": EnvelopeTemporalPapel(
        papel="holdout_externo",
        inicio=date(2025, 10, 5),
        fim=date(2026, 6, 27),
        data_referencia=date(2026, 6, 27),
    ),
}

FORMATOS_PERIODO_CANONICO: tuple[str, ...] = (
    "se_faixa",
    "trimestre_semestre",
    "faixa_meses",
    "mes_isolado",
    "dd_mm",
    "relativo",
)

_MESES_PT: tuple[str, ...] = (
    "janeiro",
    "fevereiro",
    "março",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
)

_MES_POR_NOME: dict[str, int] = {}
for _idx_m, _nome_m in enumerate(_MESES_PT, start=1):
    _MES_POR_NOME[_nome_m] = _idx_m
    _sem_acento_m = "".join(
        ch for ch in unicodedata.normalize("NFKD", _nome_m) if not unicodedata.combining(ch)
    )
    _MES_POR_NOME[_sem_acento_m] = _idx_m

_ORDINAL_IDX: dict[str, int] = {
    "1": 1,
    "1º": 1,
    "1o": 1,
    "primeiro": 1,
    "2": 2,
    "2º": 2,
    "2o": 2,
    "segundo": 2,
    "3": 3,
    "3º": 3,
    "3o": 3,
    "terceiro": 3,
    "4": 4,
    "4º": 4,
    "4o": 4,
    "quarto": 4,
}

_PADRAO_MES = "|".join(sorted(_MES_POR_NOME, key=len, reverse=True))
_RE_SE_PARSED = re.compile(
    r"\b(?:SE|semanas?\s+epidemiol[oó]gicas?)\s*0*(\d{1,2})"
    r"(?:\s*(?:a|[-–]|at[eé])\s*(?:SE\s*)?0*(\d{1,2}))?"
    r"\s*(?:de|/|do\s+ano\s+de)\s*(20\d{2})\b",
    flags=re.IGNORECASE,
)
_RE_DD_MM_AAAA = re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b")
_RE_ISO_DATA = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
_RE_TRIM_SEM = re.compile(
    r"\b(1[ºo]?|2[ºo]?|3[ºo]?|4[ºo]?|primeiro|segundo|terceiro|quarto)\s+"
    r"(trimestre|semestre)(?:\s+(?:de\s+)?|\s*/\s*)(20\d{2})\b",
    flags=re.IGNORECASE,
)
_RE_FAIXA_MESES = re.compile(
    rf"\b({_PADRAO_MES})\s+(?:a|e|at[eé])\s+({_PADRAO_MES})(?:\s+(?:de\s+)?|\s*/\s*)(20\d{{2}})\b",
    flags=re.IGNORECASE,
)
_RE_MES_ISOLADO = re.compile(
    rf"\b({_PADRAO_MES})(?:\s+(?:de\s+)?|\s*/\s*)(20\d{{2}})\b",
    flags=re.IGNORECASE,
)
_RE_ANO_SOLTO = re.compile(r"\b(20\d{2})\b")
_RE_CTX_MANUAL_2024 = re.compile(
    r"(?:manual|guia|edi[cç][aã]o|minist[eé]rio|vigil[aâ]ncia|ms)\s*(?:de\s*)?$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class PeriodoCanonico:
    """Sub-intervalo fechado TIMEX3/ISO-8601 renderizado para um papel."""

    inicio: date
    fim: date
    formato: str
    texto: str
    data_referencia: date

    def para_dict(self) -> dict[str, str]:
        return {
            "inicio": self.inicio.isoformat(),
            "fim": self.fim.isoformat(),
            "formato": self.formato,
            "texto": self.texto,
            "data_referencia": self.data_referencia.isoformat(),
        }


def validar_disjuncao_envelopes_temporais(folga_min_dias: int = 7) -> None:
    """Valida que os 6 envelopes são disjuntos com separação mínima de ``folga_min_dias``."""
    ordenados = sorted(ENVELOPES_TEMPORAIS_POR_PAPEL.values(), key=lambda e: (e.inicio, e.fim))
    for ant, prox in zip(ordenados, ordenados[1:], strict=False):
        folga_dias = (prox.inicio - ant.fim).days - 1
        if folga_dias < folga_min_dias:
            raise ValueError(
                f"folga insuficiente entre {ant.papel} ({ant.fim}) e {prox.papel} ({prox.inicio}): {folga_dias}d",
            )


def _semanas_validas_envelope(env: EnvelopeTemporalPapel) -> list[tuple[int, int, date, date]]:
    saida: list[tuple[int, int, date, date]] = []
    for ano in range(env.inicio.year - 1, env.fim.year + 2):
        for w in range(1, semanas_no_ano_epidemiologico(ano) + 1):
            wk = Week(ano, w)
            ini, fim = wk.startdate(), wk.enddate()
            if ini >= env.inicio and fim <= env.fim:
                saida.append((ano, w, ini, fim))
    return saida


def _meses_completos_envelope(env: EnvelopeTemporalPapel) -> list[tuple[int, int, date, date]]:
    saida: list[tuple[int, int, date, date]] = []
    for ano in range(env.inicio.year, env.fim.year + 1):
        for mes in range(1, 13):
            ini = date(ano, mes, 1)
            fim = date(ano, mes, calendar.monthrange(ano, mes)[1])
            if ini >= env.inicio and fim <= env.fim:
                saida.append((ano, mes, ini, fim))
    return saida


def _trimestres_semestres_envelope(
    env: EnvelopeTemporalPapel,
) -> list[tuple[str, date, date]]:
    opcoes: list[tuple[str, date, date]] = []
    ordinais = ("1º", "2º", "3º", "4º")
    extensos = ("primeiro", "segundo")
    for ano in range(env.inicio.year, env.fim.year + 1):
        for idx_q in range(1, 5):
            m_ini = (idx_q - 1) * 3 + 1
            m_fim = idx_q * 3
            ini = date(ano, m_ini, 1)
            fim = date(ano, m_fim, calendar.monthrange(ano, m_fim)[1])
            if ini >= env.inicio and fim <= env.fim:
                opcoes.append((f"{ordinais[idx_q - 1]} trimestre de {ano}", ini, fim))
        for idx_s in range(1, 3):
            m_ini = 1 if idx_s == 1 else 7
            m_fim = 6 if idx_s == 1 else 12
            ini = date(ano, m_ini, 1)
            fim = date(ano, m_fim, calendar.monthrange(ano, m_fim)[1])
            if ini >= env.inicio and fim <= env.fim:
                rotulo = ordinais[idx_s - 1] if idx_s == 2 else extensos[idx_s - 1]
                opcoes.append((f"{rotulo} semestre de {ano}", ini, fim))
    return opcoes


def _render_se_faixa(env: EnvelopeTemporalPapel, rng: random.Random) -> PeriodoCanonico:
    sems = _semanas_validas_envelope(env)
    por_ano: dict[int, list[tuple[int, date, date]]] = {}
    for ano, w, ini, fim in sems:
        por_ano.setdefault(ano, []).append((w, ini, fim))
    ano = rng.choice(sorted(por_ano))
    lista = por_ano[ano]
    i0 = rng.randrange(len(lista))
    passo = rng.randint(0, min(11, len(lista) - 1 - i0))
    w1, ini, _ = lista[i0]
    w2, _, fim = lista[i0 + passo]
    texto = f"SE {w1:02d} de {ano}" if w1 == w2 else f"SE {w1:02d} a {w2:02d} de {ano}"
    return PeriodoCanonico(ini, fim, "se_faixa", texto, env.data_referencia)


def _render_trimestre_semestre(env: EnvelopeTemporalPapel, rng: random.Random) -> PeriodoCanonico:
    opcoes = _trimestres_semestres_envelope(env)
    if not opcoes:
        return _render_mes_isolado(env, rng)
    txt, ini, fim = rng.choice(opcoes)
    return PeriodoCanonico(ini, fim, "trimestre_semestre", txt, env.data_referencia)


def _render_faixa_meses(env: EnvelopeTemporalPapel, rng: random.Random) -> PeriodoCanonico:
    meses = _meses_completos_envelope(env)
    pares = [
        (meses[i], meses[j])
        for i in range(len(meses))
        for j in range(i + 1, min(len(meses), i + 4))
        if meses[i][0] == meses[j][0]
    ]
    if not pares:
        return _render_mes_isolado(env, rng)
    (ano, m1, ini, _), (_, m2, _, fim) = rng.choice(pares)
    texto = f"{_MESES_PT[m1 - 1]} a {_MESES_PT[m2 - 1]} de {ano}"
    return PeriodoCanonico(ini, fim, "faixa_meses", texto, env.data_referencia)


def _render_mes_isolado(env: EnvelopeTemporalPapel, rng: random.Random) -> PeriodoCanonico:
    ano, mes, ini, fim = rng.choice(_meses_completos_envelope(env))
    return PeriodoCanonico(ini, fim, "mes_isolado", f"{_MESES_PT[mes - 1]} de {ano}", env.data_referencia)


def _render_dd_mm(env: EnvelopeTemporalPapel, rng: random.Random) -> PeriodoCanonico:
    span = (env.fim - env.inicio).days
    off1 = rng.randint(0, max(0, span - 14))
    dur = rng.randint(7, min(35, span - off1))
    ini = env.inicio + timedelta(days=off1)
    fim = ini + timedelta(days=dur)
    texto = f"de {ini:%d/%m/%Y} a {fim:%d/%m/%Y}"
    return PeriodoCanonico(ini, fim, "dd_mm", texto, env.data_referencia)


def _render_relativo(env: EnvelopeTemporalPapel, rng: random.Random) -> PeriodoCanonico:
    ref = env.data_referencia
    mes_ant = 12 if ref.month == 1 else ref.month - 1
    ano_ant = ref.year - 1 if ref.month == 1 else ref.year
    candidatos = [
        ("nas últimas 4 semanas", ref - timedelta(days=27), ref),
        ("nos últimos 30 dias", ref - timedelta(days=29), ref),
        ("nos últimos 60 dias", ref - timedelta(days=59), ref),
        (
            "no mês anterior",
            date(ano_ant, mes_ant, 1),
            date(ano_ant, mes_ant, calendar.monthrange(ano_ant, mes_ant)[1]),
        ),
    ]
    validos = [(txt, ini, fim) for txt, ini, fim in candidatos if env.inicio <= ini and fim <= env.fim]
    if not validos:
        return _render_dd_mm(env, rng)
    txt, ini, fim = rng.choice(validos)
    return PeriodoCanonico(ini, fim, "relativo", txt, ref)


_RENDERIZADORES_PERIODO = {
    "se_faixa": _render_se_faixa,
    "trimestre_semestre": _render_trimestre_semestre,
    "faixa_meses": _render_faixa_meses,
    "mes_isolado": _render_mes_isolado,
    "dd_mm": _render_dd_mm,
    "relativo": _render_relativo,
}


def sortear_periodo_canonico(
    papel: str,
    rng: random.Random,
    *,
    formato: str | None = None,
) -> PeriodoCanonico:
    """Sorteia sub-intervalo estritamente contido no envelope temporal do papel."""
    if papel not in ENVELOPES_TEMPORAIS_POR_PAPEL:
        raise ValueError(f"papel desconhecido para período canônico: {papel!r}")
    fmt = formato or rng.choice(FORMATOS_PERIODO_CANONICO)
    if fmt not in _RENDERIZADORES_PERIODO:
        raise ValueError(f"formato de período inválido: {fmt!r}")
    return _RENDERIZADORES_PERIODO[fmt](ENVELOPES_TEMPORAIS_POR_PAPEL[papel], rng)


def gerar_periodos_canonicos_referencia(papel: str) -> tuple[str, ...]:
    """Gera strings de referência não-relativas contidas no envelope de ``papel``."""
    rng = random.Random(f"ref_periodos|{papel}")
    formatos_fixos = ("se_faixa", "trimestre_semestre", "faixa_meses", "mes_isolado", "dd_mm")
    itens = [sortear_periodo_canonico(papel, rng, formato=fmt).texto for fmt in formatos_fixos for _ in range(2)]
    return tuple(dict.fromkeys(itens))


def _checar_mencoes_se(
    texto: str,
    env: EnvelopeTemporalPapel,
    spans_cobertos: list[tuple[int, int]],
) -> str | None:
    for m in _RE_SE_PARSED.finditer(texto):
        spans_cobertos.append(m.span())
        w1 = int(m.group(1))
        w2 = int(m.group(2)) if m.group(2) else w1
        ano = int(m.group(3))
        if w2 < w1:
            return f"SE invertida: {m.group(0)}"
        try:
            ini = Week(ano, w1).startdate()
            fim = Week(ano, w2).enddate()
        except ValueError:
            return f"SE inválida: {m.group(0)}"
        if ini < env.inicio or fim > env.fim:
            return f"SE fora do envelope de {env.papel}: {m.group(0)}"
    return None


def _checar_mencoes_datas_numericas(
    texto: str,
    env: EnvelopeTemporalPapel,
    spans_cobertos: list[tuple[int, int]],
) -> str | None:
    padroes = ((_RE_DD_MM_AAAA, True), (_RE_ISO_DATA, False))
    for regex, eh_dmy in padroes:
        for m in regex.finditer(texto):
            spans_cobertos.append(m.span())
            ano, mes, dia = (int(m.group(3)), int(m.group(2)), int(m.group(1))) if eh_dmy else (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            try:
                d = date(ano, mes, dia)
            except ValueError:
                return f"data inválida: {m.group(0)}"
            if d < env.inicio or d > env.fim:
                return f"data fora do envelope de {env.papel}: {m.group(0)}"
    return None


def _checar_trimestres_semestres(
    texto: str,
    env: EnvelopeTemporalPapel,
    spans_cobertos: list[tuple[int, int]],
) -> str | None:
    for m in _RE_TRIM_SEM.finditer(texto):
        spans_cobertos.append(m.span())
        idx = _ORDINAL_IDX[m.group(1).lower()]
        unidade = m.group(2).lower()
        ano = int(m.group(3))
        if unidade == "trimestre":
            m_ini, m_fim = (idx - 1) * 3 + 1, idx * 3
        elif idx <= 2:
            m_ini, m_fim = (1, 6) if idx == 1 else (7, 12)
        else:
            return f"semestre inválido: {m.group(0)}"
        ini = date(ano, m_ini, 1)
        fim = date(ano, m_fim, calendar.monthrange(ano, m_fim)[1])
        if ini < env.inicio or fim > env.fim:
            return f"{unidade} fora do envelope de {env.papel}: {m.group(0)}"
    return None


def _checar_meses_com_ano(
    texto: str,
    env: EnvelopeTemporalPapel,
    spans_cobertos: list[tuple[int, int]],
) -> str | None:
    for m in _RE_FAIXA_MESES.finditer(texto):
        spans_cobertos.append(m.span())
        m1, m2, ano = _MES_POR_NOME[m.group(1).lower()], _MES_POR_NOME[m.group(2).lower()], int(m.group(3))
        if m2 < m1:
            return f"faixa de meses invertida: {m.group(0)}"
        ini = date(ano, m1, 1)
        fim = date(ano, m2, calendar.monthrange(ano, m2)[1])
        if ini < env.inicio or fim > env.fim:
            return f"faixa de meses fora do envelope de {env.papel}: {m.group(0)}"
    for m in _RE_MES_ISOLADO.finditer(texto):
        if any(a <= m.start() and m.end() <= b for a, b in spans_cobertos):
            continue
        spans_cobertos.append(m.span())
        mes, ano = _MES_POR_NOME[m.group(1).lower()], int(m.group(2))
        ini = date(ano, mes, 1)
        fim = date(ano, mes, calendar.monthrange(ano, mes)[1])
        if ini < env.inicio or fim > env.fim:
            return f"mês fora do envelope de {env.papel}: {m.group(0)}"
    return None


def _checar_anos_isolados(
    texto: str,
    env: EnvelopeTemporalPapel,
    spans_cobertos: list[tuple[int, int]],
    anos_extras: set[int],
    permitir_manual_2024: bool,
) -> str | None:
    for m in _RE_ANO_SOLTO.finditer(texto):
        if any(a <= m.start() and m.end() <= b for a, b in spans_cobertos):
            continue
        ano = int(m.group(1))
        if ano in anos_extras:
            continue
        if permitir_manual_2024 and ano == 2024 and _RE_CTX_MANUAL_2024.search(texto[max(0, m.start() - 32) : m.start()]):
            continue
        if not (env.inicio.year <= ano <= env.fim.year):
            return f"ano isolado fora do envelope de {env.papel}: {ano}"
        for outro in ENVELOPES_TEMPORAIS_POR_PAPEL.values():
            if outro.papel != env.papel and outro.inicio.year <= ano <= outro.fim.year:
                return f"ano isolado cruza fronteira com {outro.papel} em {env.papel}: {ano}"
    return None


def validar_datas_texto_envelope(
    texto: str,
    papel: str,
    *,
    anos_extras_permitidos: set[int] | None = None,
    permitir_ano_manual_2024: bool = False,
) -> str | None:
    """Retorna motivo de violação temporal se ``texto`` sair do envelope de ``papel``."""
    if not texto or papel not in ENVELOPES_TEMPORAIS_POR_PAPEL:
        return None
    txt = unicodedata.normalize("NFC", texto)
    env = ENVELOPES_TEMPORAIS_POR_PAPEL[papel]
    spans: list[tuple[int, int]] = []
    for checador in (
        _checar_mencoes_se,
        _checar_mencoes_datas_numericas,
        _checar_trimestres_semestres,
        _checar_meses_com_ano,
    ):
        erro = checador(txt, env, spans)
        if erro is not None:
            return erro
    return _checar_anos_isolados(
        txt,
        env,
        spans,
        anos_extras_permitidos or set(),
        permitir_ano_manual_2024,
    )
