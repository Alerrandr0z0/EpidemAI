"""Set-Difference Scope-Faithfulness Gate determinístico para consultas externas."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from .catalogo import Catalogo, Operacao, Parametro, Planejamento, Primitivo
from .contratos import SpanExtraido

SHADOW_LABELS_PADRAO: dict[str, str] = {
    "filtro_demografico": "sexo, gênero, mulheres, homens, faixa etária, crianças, idosos ou raça/cor",
    "localidade_territorio": "estado, UF, município, cidade, bairro ou região",
    "condicao_clinica": "UTI, internação hospitalar, óbito, gestante, vacinação ou enfermaria",
    "exame_ou_biomarcador": "exame laboratorial, ciclo Ct, carga viral, cópias/mL, troponina ou temperatura",
    "gasto_ou_privado": "gasto financeiro, custo em farmácia, renda familiar ou população flutuante",
    "rastreamento_gps": "trajeto, localização por GPS ou monitoramento individual de contatos",
    "atributo_extra": "idioma, autor, fabricante, dose anterior ou recorte específico",
    "metrica_ou_comparacao": "taxa, letalidade, incidência, média, mediana, percentual, ranking ou comparação",
}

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

_RE_VARIAVEL_QUANTITATIVA_EXTRA = re.compile(
    r"\b(gasto\w*|custo\w*|farm[áa]cia\w*|gps|trajeto|carga\s+viral|c[óo]pias|"
    r"ciclo\s+ct|troponina|doses?\s+anteriores?|temperatura\s+corporal|"
    r"renda\s+familiar|popula[çc][ãa]o\s+flutuante|horas\s+em\s+m[ée]dia|"
    r"dura[çc][ãa]o\s+em\s+horas)\b",
    flags=re.IGNORECASE,
)

_RE_TEMPO_RELATIVO = re.compile(
    r"\b(ano\s+passado|[úu]ltimo\s+ano|m[êe]s\s+passado|neste\s+ano|"
    r"recentemente|ultimamente|este\s+ano\s+ou\s+o\s+anterior)\b",
    flags=re.IGNORECASE,
)

_MARCADORES_NEGACAO_JANELA = ("sem ", "não ", "nao ", "exceto ", "fora d", "menos ", "excluindo ")


def _norm(texto: str) -> str:
    txt = unicodedata.normalize("NFKD", texto)
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", txt).strip().lower()


def rotulos_para_operacao(op: Operacao) -> tuple[list[str], dict[str, str]]:
    """Retorna rótulos de extração para os parâmetros da operação e mapa rótulo->param."""
    rotulos: list[str] = []
    mapa: dict[str, str] = {}
    for nome, param in op.parametros.items():
        if param.descricao:
            rotulo = param.descricao
        else:
            rotulo = _ROTULOS_PARAMETRO_PT.get(nome, f"{nome} ({param.tipo})")
        rotulos.append(rotulo)
        mapa[rotulo] = nome
    return rotulos, mapa


def _sobrepoe(a_ini: int, a_fim: int, b_ini: int, b_fim: int) -> bool:
    return max(a_ini, b_ini) < min(a_fim, b_fim)


def escopo_positivo_operacao(op: Operacao) -> str:
    """Extrai a parte positiva da descrição/recorte, removendo cláusulas 'sem recortes...'."""
    bruto = f"{op.rotulo}. {op.descricao}. {op.recorte_publico}."
    cortado = re.split(
        r"\bsem\s+(?:recortes?|estratifica[çc][ãa]o|detalhe)\b",
        bruto,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    extras = " ".join(
        [*op.metricas_suportadas, *op.escopo_fixo_aceito, *op.dimensoes_suportadas, *op.parametros.keys()]
    )
    return _norm(f"{cortado} {extras}")


def _coberto_por_escopo_fixo(span_texto: str, escopo_norm: str) -> bool:
    toks = [t for t in re.findall(r"[a-z0-9_]+", _norm(span_texto)) if len(t) >= 3]
    return bool(toks) and all(t in escopo_norm for t in toks)


def _tem_negacao_antes(pergunta: str, inicio: int) -> bool:
    janela = _norm(pergunta[max(0, inicio - 25) : inicio])
    return any(m in janela for m in _MARCADORES_NEGACAO_JANELA)


def _converter_numero(bruto: str, param: Parametro) -> Primitivo | None:
    padrao = r"-?\d+" if param.tipo == "inteiro" else r"-?\d+(?:[.,]\d+)?"
    m = re.search(padrao, bruto)
    if not m:
        return None
    val: Primitivo = int(m.group(0)) if param.tipo == "inteiro" else float(m.group(0).replace(",", "."))
    try:
        param.validar_valor(val)
    except ValueError:
        return None
    return val


def _converter_valor(texto: str, param: Parametro, pergunta: str, inicio: int, fim: int) -> Primitivo | None:
    bruto = texto.strip()
    if param.tipo in ("inteiro", "numero"):
        return _converter_numero(bruto, param)
    if param.tipo == "booleano":
        low = _norm(bruto)
        if low in ("true", "verdadeiro"):
            return True
        if low in ("false", "falso"):
            return False
        janela = _norm(pergunta[max(0, inicio - 18) : min(len(pergunta), fim + 18)])
        if any(k in janela for k in ("apenas ativos", "somente ativos", "apenas_ativos true")):
            return True
        if any(k in janela for k in ("apenas_ativos false", "incluindo inativos")):
            return False
        return None
    if param.enum:
        bn = _norm(bruto)
        for item in param.enum:
            if isinstance(item, str) and (_norm(item) == bn or _norm(item) in bn):
                return item
        return None
    return bruto or None


def _coletar_candidatos(
    pergunta: str,
    op: Operacao,
    spans_slots: list[SpanExtraido],
    mapa_rotulo_param: dict[str, str],
) -> dict[str, list[tuple[Primitivo, int, int]]]:
    candidatos: dict[str, list[tuple[Primitivo, int, int]]] = {k: [] for k in op.parametros}
    for sp in spans_slots:
        nome = mapa_rotulo_param.get(sp.rotulo)
        if nome is None or nome not in op.parametros:
            continue
        val = _converter_valor(sp.texto, op.parametros[nome], pergunta, sp.inicio, sp.fim)
        if val is not None:
            candidatos[nome].append((val, sp.inicio, sp.fim))

    for nome, param in op.parametros.items():
        if candidatos[nome]:
            continue
        if param.tipo == "booleano":
            for m in re.finditer(r"\b(true|false)\b", pergunta, flags=re.IGNORECASE):
                candidatos[nome].append((m.group(1).lower() == "true", m.start(), m.end()))
        elif param.tipo == "texto" and param.enum:
            for item in param.enum:
                if isinstance(item, str):
                    m = re.search(rf"(?<!\w){re.escape(item)}(?!\w)", pergunta, flags=re.IGNORECASE)
                    if m:
                        candidatos[nome].append((item, m.start(), m.end()))
    return candidatos


def extrair_argumentos_fechados(
    pergunta: str,
    op: Operacao,
    spans_slots: list[SpanExtraido],
    mapa_rotulo_param: dict[str, str],
) -> tuple[dict[str, Primitivo], list[tuple[int, int]], bool, list[str]]:
    """Converte spans extraídos em argumentos tipados; detecta multiplicidade e faltantes."""
    candidatos = _coletar_candidatos(pergunta, op, spans_slots, mapa_rotulo_param)
    args: dict[str, Primitivo] = {}
    spans_usados: list[tuple[int, int]] = []
    faltantes: list[str] = []
    multiplicidade = False

    for nome, param in op.parametros.items():
        vistos: set[Any] = set()
        distintos: list[tuple[Primitivo, int, int]] = []
        for val, ini, fim in candidatos[nome]:
            chave = (type(val), val)
            if chave not in vistos:
                vistos.add(chave)
                distintos.append((val, ini, fim))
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
            args[nome] = distintos[0][0]
            spans_usados.append((distintos[0][1], distintos[0][2]))

    return args, spans_usados, multiplicidade, faltantes


def _coletar_restricoes(
    pergunta: str,
    op: Operacao,
    spans_shadow: list[SpanExtraido],
    spans_usados: list[tuple[int, int]],
    multiplicidade: bool,
    score_shadow_min: float,
) -> list[str]:
    restricoes: list[str] = []
    if multiplicidade and not op.permite_comparacao:
        restricoes.append("multiplicidade_parametro_escalar")
    if not op.permite_comparacao and not op.permite_serie:
        for m in _RE_METRICA_DERIVADA.finditer(pergunta):
            if _norm(m.group(0)) not in escopo_positivo_operacao(op):
                restricoes.append(f"metrica_derivada:{m.group(0)}")
    for m in _RE_NEGACAO_EXPLICITA.finditer(pergunta):
        restricoes.append(f"negacao_explicita:{m.group(0)}")

    escopo_pos = escopo_positivo_operacao(op)
    for m in _RE_VARIAVEL_QUANTITATIVA_EXTRA.finditer(pergunta):
        if not _coberto_por_escopo_fixo(m.group(0), escopo_pos):
            restricoes.append(f"variavel_fora_catalogo:{m.group(0)}")

    for sp in spans_shadow:
        if sp.score < score_shadow_min:
            continue
        if any(_sobrepoe(sp.inicio, sp.fim, u_ini, u_fim) for u_ini, u_fim in spans_usados):
            continue
        if _tem_negacao_antes(pergunta, sp.inicio):
            restricoes.append(f"negacao:{sp.texto}")
            continue
        if not _coberto_por_escopo_fixo(sp.texto, escopo_pos):
            restricoes.append(f"shadow:{sp.texto}")
    return list(dict.fromkeys(restricoes))


def detectar_restricao_fora_catalogo(
    pergunta: str,
    catalogo: Catalogo,
    spans_shadow: list[SpanExtraido],
    *,
    score_min: float = 0.35,
) -> tuple[str, ...]:
    """Verifica se a pergunta contém restrição/variável claramente fora de todas as operações."""
    if not catalogo.operacoes:
        return ()
    for op in catalogo.operacoes:
        if not _coletar_restricoes(pergunta, op, spans_shadow, [], False, score_min):
            return ()
    return tuple(
        _coletar_restricoes(pergunta, catalogo.operacoes[0], spans_shadow, [], False, score_min)
    )


def avaliar_escopo_e_planejar(
    pergunta: str,
    catalogo: Catalogo,
    op: Operacao | None,
    spans_slots: list[SpanExtraido],
    spans_shadow: list[SpanExtraido],
    mapa_rotulo_param: dict[str, str],
    *,
    score_shadow_min: float = 0.35,
) -> Planejamento:
    """Aplica o Set-Difference Scope-Faithfulness Gate e devolve Planejamento fechado."""
    if not catalogo.operacoes or op is None:
        return Planejamento(
            acao="nao_suportado",
            operacao=None,
            argumentos={},
            esclarecimento="Nenhuma operação analítica está configurada no catálogo atual.",
            restricoes_nao_mapeadas=["catalog_empty"],
        )

    args, spans_usados, multiplicidade, faltantes = extrair_argumentos_fechados(
        pergunta, op, spans_slots, mapa_rotulo_param
    )
    restricoes = _coletar_restricoes(
        pergunta, op, spans_shadow, spans_usados, multiplicidade, score_shadow_min
    )
    if restricoes:
        return Planejamento(
            acao="nao_suportado",
            operacao=None,
            argumentos={},
            esclarecimento="O pedido exige recortes ou métricas não suportados pelo catálogo.",
            restricoes_nao_mapeadas=restricoes,
        )

    if faltantes or _RE_TEMPO_RELATIVO.search(pergunta):
        return Planejamento(
            acao="clarificar",
            operacao=None,
            argumentos={},
            esclarecimento="Informe os parâmetros obrigatórios de forma explícita.",
        )

    try:
        op.validar_argumentos(args)
    except ValueError:
        return Planejamento(
            acao="clarificar",
            operacao=None,
            argumentos={},
            esclarecimento="Não foi possível validar os parâmetros informados. Esclareça o pedido.",
        )

    return Planejamento(
        acao="consultar",
        operacao=op.id,
        argumentos=args,
        esclarecimento=None,
    )
