"""Scope-Faithfulness Gate determinístico e tipagem fechada para binding encoder-only."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Literal

from epidemai.consultas.catalogo import Catalogo, Operacao, Parametro, Primitivo

SHADOW_LABELS_PT: tuple[str, ...] = (
    "filtro demográfico ou sexo ou idade",
    "localidade, estado, município ou bairro",
    "unidade clínica, UTI, internação, vacinação, gestação ou óbito",
    "exame laboratorial, biomarcador, carga viral ou sinal vital",
    "taxa, média, mediana, percentual, ranking, comparação ou série temporal",
    "gasto financeiro, renda, rastreamento GPS ou população flutuante",
)

_ROTULOS_PARAMETRO_PT: dict[str, str] = {
    "ano": "ano (quatro dígitos, ex: 2024)",
    "mes": "mês (número de 1 a 12)",
    "uf": "sigla do estado ou UF",
    "faixa_etaria": "faixa etária (criancas, adultos ou idosos)",
    "agravo": "nome do agravo ou doença",
    "apenas_ativos": "filtro apenas_ativos (true ou false)",
}

_RE_METRICA_DERIVADA = re.compile(
    r"\b(taxa|letalidade|incid[êe]ncia|mortalidade|m[ée]dia|mediana|percentual|"
    r"propor[çc][ãa]o|excesso|ranking|s[ée]rie\s+(?:anual|mensal|temporal)|"
    r"compar(?:e|ar|a[çc][ãa]o)|diferen[çc]a\s+entre)\b",
    flags=re.IGNORECASE,
)

_RE_NEGACAO_EXPLICITA = re.compile(
    r"\b(sem\s+(?:interna[çc][ãa]o|uti|vacin\w*)|n[ãa]o\s+vacinad\w*|"
    r"exceto\s+\w+|fora\s+d[eo]\s+munic[íi]pio)\b",
    flags=re.IGNORECASE,
)

_RE_TEMPO_RELATIVO = re.compile(
    r"\b(ano\s+passado|[úu]ltimo\s+ano|m[êe]s\s+passado|neste\s+ano|"
    r"recentemente|ultimamente|este\s+ano\s+ou\s+o\s+anterior)\b",
    flags=re.IGNORECASE,
)

_MARCADORES_NEGACAO_JANELA = ("sem ", "não ", "nao ", "exceto ", "fora d", "menos ", "excluindo ")


@dataclass(frozen=True)
class SpanExtraido:
    """Span textual extraído por um modelo encoder-only."""

    texto: str
    rotulo: str
    inicio: int
    fim: int
    score: float


@dataclass(frozen=True)
class ResultadoEscopo:
    """Decisão estruturada do Scope-Faithfulness Gate."""

    acao: Literal["consultar", "clarificar", "nao_suportado"]
    rota: Literal["CONFIRMAR", "CLARIFICAR", "NAO_RESPONDIVEL"]
    motivo: str
    operacao: str | None = None
    argumentos: dict[str, Primitivo] | None = None
    restricoes_nao_mapeadas: tuple[str, ...] = ()


def _norm(texto: str) -> str:
    txt = unicodedata.normalize("NFKD", texto)
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", txt).strip().lower()


def rotulos_para_operacao(op: Operacao) -> tuple[list[str], dict[str, str]]:
    """Retorna rótulos de extração para os parâmetros da operação e mapa rótulo->param."""
    rotulos: list[str] = []
    mapa: dict[str, str] = {}
    for nome, param in op.parametros.items():
        rotulo = _ROTULOS_PARAMETRO_PT.get(nome, f"{nome} ({param.tipo})")
        rotulos.append(rotulo)
        mapa[rotulo] = nome
    return rotulos, mapa


def _sobrepoe(a_ini: int, a_fim: int, b_ini: int, b_fim: int) -> bool:
    return max(a_ini, b_ini) < min(a_fim, b_fim)


def _escopo_positivo_operacao(op: Operacao) -> str:
    """Extrai somente a parte positiva da descrição/recorte, removendo cláusulas 'sem recortes...'."""
    bruto = f"{op.rotulo}. {op.descricao}. {op.recorte_publico}"
    cortado = re.split(
        r"\bsem\s+(?:recortes?|estratifica[çc][ãa]o|detalhe)\b",
        bruto,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return _norm(cortado)


def _coberto_por_escopo_fixo(span_texto: str, escopo_norm: str) -> bool:
    toks = [t for t in re.findall(r"[a-z0-9_]+", _norm(span_texto)) if len(t) >= 3]
    if not toks:
        return False
    return all(t in escopo_norm for t in toks)


def _tem_negacao_antes(pergunta: str, inicio: int) -> bool:
    janela = _norm(pergunta[max(0, inicio - 25) : inicio])
    return any(m in janela for m in _MARCADORES_NEGACAO_JANELA)


def _converter_valor(texto: str, param: Parametro, pergunta: str, inicio: int, fim: int) -> Primitivo | None:
    bruto = texto.strip()
    if param.tipo == "inteiro":
        m = re.search(r"-?\d+", bruto)
        if not m:
            return None
        val = int(m.group(0))
        try:
            param.validar_valor(val)
        except ValueError:
            return None
        return val
    if param.tipo == "numero":
        m = re.search(r"-?\d+(?:[.,]\d+)?", bruto)
        if not m:
            return None
        val_f = float(m.group(0).replace(",", "."))
        try:
            param.validar_valor(val_f)
        except ValueError:
            return None
        return val_f
    if param.tipo == "booleano":
        low = _norm(bruto)
        if low in ("true", "verdadeiro"):
            return True
        if low in ("false", "falso"):
            return False
        janela = _norm(pergunta[max(0, inicio - 18) : min(len(pergunta), fim + 18)])
        if "apenas ativos" in janela or "somente ativos" in janela or "apenas_ativos true" in janela:
            return True
        if "apenas_ativos false" in janela or "incluindo inativos" in janela:
            return False
        return None
    # texto
    if param.enum:
        bn = _norm(bruto)
        for item in param.enum:
            if isinstance(item, str) and (_norm(item) == bn or _norm(item) in bn):
                return item
        return None
    return bruto or None


def extrair_argumentos_fechados(
    pergunta: str,
    op: Operacao,
    spans_slots: list[SpanExtraido],
    mapa_rotulo_param: dict[str, str],
) -> tuple[dict[str, Primitivo], list[tuple[int, int]], bool, list[str]]:
    """Converte spans extraídos em argumentos tipados; detecta multiplicidade escalar e faltantes."""
    candidatos: dict[str, list[tuple[Primitivo, int, int]]] = {k: [] for k in op.parametros}

    for sp in spans_slots:
        nome = mapa_rotulo_param.get(sp.rotulo)
        if nome is None or nome not in op.parametros:
            continue
        val = _converter_valor(sp.texto, op.parametros[nome], pergunta, sp.inicio, sp.fim)
        if val is not None:
            candidatos[nome].append((val, sp.inicio, sp.fim))

    # Fallback literal estrito apenas para parâmetros explícitos que aparecem na pergunta
    # quando o extrator não retornou o span (ex.: sigla UF exata ou boolean literal true/false)
    for nome, param in op.parametros.items():
        if candidatos[nome]:
            continue
        if param.tipo == "booleano":
            for m in re.finditer(r"\b(true|false)\b", pergunta, flags=re.IGNORECASE):
                val_b = m.group(1).lower() == "true"
                candidatos[nome].append((val_b, m.start(), m.end()))
        elif param.tipo == "texto" and param.enum:
            for item in param.enum:
                if isinstance(item, str):
                    m = re.search(rf"(?<!\w){re.escape(item)}(?!\w)", pergunta, flags=re.IGNORECASE)
                    if m:
                        candidatos[nome].append((item, m.start(), m.end()))

    args: dict[str, Primitivo] = {}
    spans_usados: list[tuple[int, int]] = []
    faltantes: list[str] = []
    multiplicidade = False

    for nome, param in op.parametros.items():
        lista = candidatos[nome]
        distintos: list[tuple[Primitivo, int, int]] = []
        vistos: set[Any] = set()
        for val, ini, fim in lista:
            chave = (type(val), val)
            if chave not in vistos:
                vistos.add(chave)
                distintos.append((val, ini, fim))
        # Checar também multiplicidade numérica literal na pergunta para ano/mes
        if param.tipo == "inteiro" and nome == "ano":
            anos_lit = {
                int(m.group(0))
                for m in re.finditer(r"\b(20[1-3]\d)\b", pergunta)
                if (param.minimo is None or int(m.group(0)) >= param.minimo)
                and (param.maximo is None or int(m.group(0)) <= param.maximo)
            }
            if len(anos_lit) >= 2:
                multiplicidade = True
        if len(distintos) >= 2:
            multiplicidade = True
        if not distintos:
            faltantes.append(nome)
        else:
            val0, ini0, fim0 = distintos[0]
            args[nome] = val0
            spans_usados.append((ini0, fim0))

    return args, spans_usados, multiplicidade, faltantes


def avaliar_escopo_e_planejar(
    pergunta: str,
    catalogo: Catalogo,
    op: Operacao | None,
    spans_slots: list[SpanExtraido],
    spans_shadow: list[SpanExtraido],
    mapa_rotulo_param: dict[str, str],
    *,
    score_shadow_min: float = 0.40,
) -> ResultadoEscopo:
    """Aplica o Set-Difference Scope-Faithfulness Gate de forma fail-closed."""
    if not catalogo.operacoes or op is None:
        return ResultadoEscopo(
            acao="nao_suportado",
            rota="NAO_RESPONDIVEL",
            motivo="catalog_empty",
        )

    args, spans_usados, multiplicidade, faltantes = extrair_argumentos_fechados(
        pergunta, op, spans_slots, mapa_rotulo_param
    )

    restricoes: list[str] = []
    if multiplicidade:
        restricoes.append("multiplicidade_parametro_escalar")

    for m in _RE_METRICA_DERIVADA.finditer(pergunta):
        restricoes.append(f"metrica_derivada:{m.group(0)}")
    for m in _RE_NEGACAO_EXPLICITA.finditer(pergunta):
        restricoes.append(f"negacao_explicita:{m.group(0)}")

    escopo_pos = _escopo_positivo_operacao(op)
    for sp in spans_shadow:
        if sp.score < score_shadow_min:
            continue
        if any(_sobrepoe(sp.inicio, sp.fim, u_ini, u_fim) for u_ini, u_fim in spans_usados):
            continue
        if _tem_negacao_antes(pergunta, sp.inicio):
            restricoes.append(f"negacao:{sp.texto}")
            continue
        if _coberto_por_escopo_fixo(sp.texto, escopo_pos):
            continue
        restricoes.append(f"shadow:{sp.texto}")

    if restricoes:
        return ResultadoEscopo(
            acao="nao_suportado",
            rota="NAO_RESPONDIVEL",
            motivo="unsupported_by_catalog",
            operacao=op.id,
            restricoes_nao_mapeadas=tuple(dict.fromkeys(restricoes)),
        )

    if faltantes or _RE_TEMPO_RELATIVO.search(pergunta):
        return ResultadoEscopo(
            acao="clarificar",
            rota="CLARIFICAR",
            motivo="clarification_required",
            operacao=op.id,
        )

    try:
        op.validar_argumentos(args)
    except ValueError:
        return ResultadoEscopo(
            acao="clarificar",
            rota="CLARIFICAR",
            motivo="clarification_required",
            operacao=op.id,
        )

    return ResultadoEscopo(
        acao="consultar",
        rota="CONFIRMAR",
        motivo="confirmation_required",
        operacao=op.id,
        argumentos=args,
    )
