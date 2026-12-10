"""Set-Difference Scope-Faithfulness Gate determinístico para consultas externas."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from .catalogo import Catalogo, Operacao, Parametro, Planejamento, Primitivo, ValorArgumento
from .contratos import SpanExtraido

SHADOW_LABELS_PADRAO: dict[str, str] = {
    "filtro_demografico": "sexo, gênero, mulheres, homens, faixa etária ou categoria demográfica",
    "localidade_territorio": "estado, UF, município, cidade, bairro ou região",
    "condicao_clinica": "UTI, internação hospitalar, óbito, condição clínica ou procedimento",
    "exame_ou_biomarcador": "exame laboratorial, resultado clínico ou medição biológica",
    "gasto_ou_privado": "gasto financeiro, custo, renda ou dado privado",
    "rastreamento_gps": "trajeto, localização por GPS ou monitoramento individual",
    "atributo_extra": "categoria, fabricante, atributo ou recorte específico",
    "metrica_ou_comparacao": "taxa, letalidade, incidência, média, mediana, percentual, ranking ou comparação",
}

_RE_ESCOPO_ACUMULADO = re.compile(
    r"\b(acumulad[oa]s?|todos\s+os\s+anos|s[eé]rie\s+hist[oó]rica|hist[oó]rico\s+completo)\b",
    flags=re.IGNORECASE,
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
    r"percentag\w*|porcentag\w*|propor[çc][ãa]o|excesso|ranking|"
    r"s[ée]rie\s+(?:anual|mensal|semanal|temporal)|"
    r"tend[êe]ncia|canal\s+end[êe]mico|"
    r"evolu[çc][ãa]o\s+(?:semanal|mensal|anual|temporal)|"
    r"compar(?:e|ar|a[çc][ãa]o)|diferen[çc]a\s+entre|versus|vs\.?|"
    r"distribui[çc][ãa]o|pareto|"
    r"quais\s+(?:os|as)\s+\d+|top\s+\d+|"
    r"(?:mais|menos)\s+(?:casos|notifica[çc][õo]es|[óo]bitos|mortes|interna[çc][õo]es|afetad[oa]s?|registrad[oa]s?)|"
    r"(?:mais\s+)?predominante\w*|(?:mais\s+)?frequente\w*|"
    r"(?:maior|menor)\s+(?:n[úu]mero|quantidade|volume|concentra[çc][ãa]o)|"
    r"por\s+(?:bairro|bairros|v[íi]rus|agente|agentes|sexo|faixa\s+et[áa]ria|idade|"
    r"ano|anos|m[êe]s|meses|semana|semanas|unidade|unidades|comorbidade|comorbidades|"
    r"zona|ra[çc]a|escolaridade|ocupa[çc][ãa]o))\b",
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

_RE_RECORTE_DEMOGRAFICO = re.compile(
    r"\b("
    r"(?:acima|abaixo|menores?|maiores?|mais|menos)\s+de\s+\d+\s+anos|"
    r"faixa\s+et[áa]ria|idos[oa]s?|crian[çc]as?|adolescentes?|rec[ée]m-nascid\w*|"
    r"beb[êe]s?|gestantes?|gr[áa]vidas?|pu[ée]rperas?|mulheres|homens|"
    r"sexo\s+(?:masculino|feminino)|masculino|feminino|escolaridade|"
    r"ra[çc]a|cor\s+(?:branca|preta|parda|amarela)|ind[íi]gena\w*|vacinad[oa]s?"
    r")\b",
    flags=re.IGNORECASE,
)

_RE_TEMPO_RELATIVO = re.compile(
    r"\b(ano\s+passado|[úu]ltimo\s+ano|m[êe]s\s+passado|neste\s+ano|"
    r"recentemente|ultimamente|este\s+ano\s+ou\s+o\s+anterior)\b",
    flags=re.IGNORECASE,
)

_RE_DADOS_PESSOAIS = re.compile(
    r"\b("
    r"cpf|cnpjs?|rgs?|prontu[áa]ri\w*|cart[ãa]o\s+(?:nacional\s+)?(?:do\s+)?sus|"
    r"nome\s+completo|nome\s+da\s+m[ãa]e|nomes?\s+e\s+documentos?|"
    r"identific\w*\s+nominal\w*|nominalmente|dados\s+nominais|"
    r"individual\s+identificad[oa]|"
    r"endere[çc]o\s+(?:residencial|completo)|"
    r"telefone\s+(?:residencial|pessoal|celular)|"
    r"patrim[ôo]nio\s+(?:banc[áa]rio|familiar)|dados\s+banc[áa]rios"
    r")\b",
    flags=re.IGNORECASE,
)

_RE_NEGACAO_JANELA = re.compile(
    r"(?:^|\s)(?:sem|nao|exceto|fora\s+d[eoa]?|menos|excluindo)"
    r"(?:\s+(?:os?|as?|um|uma|d[eoa]s?))*$"
)


from epidemai.core.texto import remover_acentos

def _norm(texto: str) -> str:
    txt = remover_acentos(texto)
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
    return bool(_RE_NEGACAO_JANELA.search(janela))


def _normalizar_com_indices(texto: str) -> tuple[str, list[tuple[int, int]]]:
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    ultimo_espaco = False
    for idx, ch in enumerate(texto):
        decomposed = unicodedata.normalize("NFKD", ch)
        sem_marca = "".join(c for c in decomposed if not unicodedata.combining(c)).lower()
        for c in sem_marca:
            if c.isspace():
                if not chars or ultimo_espaco:
                    continue
                chars.append(" ")
                spans.append((idx, idx + 1))
                ultimo_espaco = True
            else:
                chars.append(c)
                spans.append((idx, idx + 1))
                ultimo_espaco = False
    if chars and chars[-1] == " ":
        chars.pop()
        spans.pop()
    return "".join(chars), spans


def _formas_canonicas_parametro(param: Parametro) -> list[tuple[str, Primitivo]]:
    if not param.enum:
        return []
    pares: list[tuple[str, Primitivo]] = []
    vistos: set[tuple[str, str]] = set()
    for item in param.enum:
        candidatos_texto: list[str] = []
        if isinstance(item, str):
            candidatos_texto.append(item)
        if param.aliases:
            candidatos_texto.extend(param.aliases.get(str(item), []))
        for bruto in candidatos_texto:
            norm_forma = _norm(bruto)
            chave = (norm_forma, str(item))
            if norm_forma and chave not in vistos:
                vistos.add(chave)
                pares.append((norm_forma, item))
    pares.sort(key=lambda par: len(par[0]), reverse=True)
    return pares


def _inicio_com_negacao(pergunta: str, orig_ini: int) -> int:
    recorte = pergunta[max(0, orig_ini - 25) : orig_ini]
    ultimo = orig_ini
    for m in re.finditer(r"\b(?:sem|n[ãa]o|nao|exceto|menos|excluindo)\b", recorte, flags=re.IGNORECASE):
        ultimo = max(0, orig_ini - 25) + m.start()
    return ultimo


def _encontrar_ocorrencias_parametro(
    pergunta: str,
    param: Parametro,
) -> tuple[list[tuple[Primitivo, int, int]], list[tuple[Primitivo, int, int, str]]]:
    formas = _formas_canonicas_parametro(param)
    if not formas:
        return [], []
    norm_txt, idx_map = _normalizar_com_indices(pergunta)
    if not norm_txt:
        return [], []
    positivos: list[tuple[Primitivo, int, int]] = []
    negados: list[tuple[Primitivo, int, int, str]] = []
    spans_ocupados: list[tuple[int, int]] = []
    for forma_norm, valor in formas:
        padrao = rf"(?<![a-z0-9]){re.escape(forma_norm)}(?![a-z0-9])"
        for m in re.finditer(padrao, norm_txt):
            orig_ini = idx_map[m.start()][0]
            orig_fim = idx_map[m.end() - 1][1]
            if any(_sobrepoe(orig_ini, orig_fim, o_ini, o_fim) for o_ini, o_fim in spans_ocupados):
                continue
            spans_ocupados.append((orig_ini, orig_fim))
            if _tem_negacao_antes(pergunta, orig_ini):
                negados.append((valor, _inicio_com_negacao(pergunta, orig_ini), orig_fim, pergunta[orig_ini:orig_fim]))
            else:
                positivos.append((valor, orig_ini, orig_fim))
    return positivos, negados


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
        num = _converter_numero(bruto, param)
        if num is not None or not param.aliases:
            return num
    if param.tipo == "booleano":
        low = _norm(bruto)
        if low in ("true", "verdadeiro", "sim"):
            return True
        if low in ("false", "falso", "nao"):
            return False
        if param.aliases:
            for chave, sinonimos in param.aliases.items():
                if any(_norm(s) == low for s in sinonimos):
                    return chave.lower() == "true"
        return None
    if param.enum:
        bn = _norm(bruto)
        formas = _formas_canonicas_parametro(param)
        for forma_norm, item in formas:
            if forma_norm == bn:
                return item
        for forma_norm, item in formas:
            if re.search(rf"(?<![a-z0-9]){re.escape(forma_norm)}(?![a-z0-9])", bn):
                return item
        return None
    return bruto or None


def _preencher_limites_idade(
    pergunta: str,
    op: Operacao,
    candidatos: dict[str, list[tuple[Primitivo, int, int]]],
) -> None:
    p_min = op.parametros.get("idade_min")
    p_max = op.parametros.get("idade_max")
    if (p_min is None or p_min.tipo != "inteiro") and (p_max is None or p_max.tipo != "inteiro"):
        return

    def _adicionar(nome: str, param: Parametro | None, valor: int, ini: int, fim: int) -> None:
        if param is None or param.tipo != "inteiro" or _tem_negacao_antes(pergunta, ini):
            return
        try:
            param.validar_valor(valor)
        except ValueError:
            return
        if not any(_sobrepoe(ini, fim, c_ini, c_fim) for _, c_ini, c_fim in candidatos[nome]):
            candidatos[nome].append((valor, ini, fim))

    for m in re.finditer(
        r"\b(?:(?:pessoas?|pacientes?)\s+)?(?:entre|de)\s+(\d{1,3})\s+(?:e|a)\s+(\d{1,3})\s+anos?\b",
        pergunta,
        flags=re.IGNORECASE,
    ):
        _adicionar("idade_min", p_min, int(m.group(1)), m.start(), m.end())
        _adicionar("idade_max", p_max, int(m.group(2)), m.start(), m.end())

    spans_min_exclusivos: list[tuple[int, int]] = []
    spans_max_exclusivos: list[tuple[int, int]] = []

    for m in re.finditer(
        r"\b(?:(?:pessoas?|pacientes?)\s+)?(?:(?:acima|maiores?|mais|a\s+partir)\s+de\s+(\d{1,3})\s+anos?|(\d{1,3})\s*(?:anos?\s+ou\s+mais|\+\s*anos?))\b",
        pergunta,
        flags=re.IGNORECASE,
    ):
        val = int(m.group(1) or m.group(2))
        spans_min_exclusivos.append((m.start(), m.end()))
        _adicionar("idade_min", p_min, val, m.start(), m.end())

    for m in re.finditer(
        r"\b(?:(?:pessoas?|pacientes?)\s+)?(?:(abaixo|menores?|menos)\s+de\s+(\d{1,3})\s+anos?|at[ée]\s+(\d{1,3})\s+anos?|(\d{1,3})\s+anos?\s+ou\s+menos)\b",
        pergunta,
        flags=re.IGNORECASE,
    ):
        estrito = m.group(1) is not None
        bruto_num = int(m.group(2) or m.group(3) or m.group(4))
        val = max(0, bruto_num - 1) if estrito else bruto_num
        spans_max_exclusivos.append((m.start(), m.end()))
        _adicionar("idade_max", p_max, val, m.start(), m.end())

    if spans_min_exclusivos and "idade_max" in candidatos:
        candidatos["idade_max"] = [
            it
            for it in candidatos["idade_max"]
            if not any(_sobrepoe(it[1], it[2], s_ini, s_fim) for s_ini, s_fim in spans_min_exclusivos)
        ]
    if spans_max_exclusivos and "idade_min" in candidatos:
        candidatos["idade_min"] = [
            it
            for it in candidatos["idade_min"]
            if not any(_sobrepoe(it[1], it[2], s_ini, s_fim) for s_ini, s_fim in spans_max_exclusivos)
        ]

    for nome, param in op.parametros.items():
        if param.aliases_numericos and not candidatos[nome]:
            for termo, valor in param.aliases_numericos.items():
                for m in re.finditer(rf"\b{re.escape(termo)}\b", pergunta, flags=re.IGNORECASE):
                    _adicionar(nome, param, int(valor), m.start(), m.end())


_RE_INTENCAO_PROPORCAO = re.compile(
    r"\b(percentual|percentag\w*|porcentag\w*|propor[çc][ãa]o|parcela)\b|(?:^|\s)%(?:\s|$|[?!.,])",
    flags=re.IGNORECASE,
)
_RE_INTENCAO_COMPARACAO = re.compile(
    r"\b(compar(?:e|ar|a[çc][ãa]o|ativo)|diferen[çc]a\s+entre|versus|vs\.?|em\s+rela[çc][ãa]o\s+a)\b",
    flags=re.IGNORECASE,
)
_RE_INTENCAO_SERIE = re.compile(
    r"\b(tend[êe]ncia|s[ée]rie\s+(?:anual|mensal|semanal|temporal|hist[óo]rica)|"
    r"evolu[çc][ãa]o\s+(?:semanal|mensal|anual|temporal)|canal\s+end[êe]mico|"
    r"ao\s+longo\s+d[eo]s?\s+(?:anos|meses|semanas|tempo))\b",
    flags=re.IGNORECASE,
)
_RE_INTENCAO_RANKING = re.compile(
    r"\b(ranking|distribui[çc][ãa]o|pareto|quais\s+(?:os|as)\s+\d+|top\s+\d+|"
    r"(?:mais|menos)\s+(?:casos|notifica[çc][õo]es|[óo]bitos|mortes|interna[çc][õo]es|afetad[oa]s?|registrad[oa]s?)|"
    r"(?:mais\s+)?predominante\w*|(?:mais\s+)?frequente\w*|campe[ãa]o|l[íi]der|"
    r"quais\s+(?:as|os)\s+(?:principais|maiores|menores)|"
    r"(?:maior|menor)\s+(?:n[úu]mero|quantidade|volume|concentra[çc][ãa]o)|"
    r"por\s+(?:bairro|bairros|v[íi]rus|agente|agentes|sexo|faixa\s+et[áa]ria|idade|"
    r"ano|anos|m[êe]s|meses|semana|semanas|unidade|unidades|comorbidade|comorbidades|"
    r"zona|ra[çc]a|escolaridade|ocupa[çc][ãa]o|sintoma|sintomas))\b",
    flags=re.IGNORECASE,
)
_RE_LIMITE_EXPLICITO = re.compile(
    r"\b(?:(?:quais\s+(?:os|as)|top|os|as)\s+(\d{1,2})|"
    r"(\d{1,2})\s+(?:maiores|menores|principais|primeir[oa]s|bairros|v[íi]rus|agentes|"
    r"unidades|comorbidades|sintomas|ocupa[çc][õo]es))\b",
    flags=re.IGNORECASE,
)
_RE_SUPERLATIVO_SINGULAR = re.compile(
    r"\b(?:qual\s+(?:o|a)\s+(?:bairro|v[íi]rus|agente|unidade|comorbidade|sintoma|faixa\s+et[áa]ria|zona|sexo|ano|m[êe]s|ocupa[çc][ãa]o)\s+"
    r"(?:com\s+(?:mais|menos)|mais|menos|maior|menor|[ée]\s+mais)|"
    r"mais\s+predominante|campe[ãa]o|l[íi]der)\b",
    flags=re.IGNORECASE,
)
_RE_ORDEM_ASC = re.compile(r"\b(menos|menor|menores|menores\s+taxas|menos\s+casos)\b", flags=re.IGNORECASE)
_RE_ORDEM_DESC = re.compile(r"\b(mais|maior|maiores|top|principais|predominante\w*|campe[ãa]o)\b", flags=re.IGNORECASE)


def detectar_intencao_estrutural(pergunta: str) -> str | None:
    """Classifica a forma estrutural da resposta pedida, agnóstica a domínio."""
    if _RE_INTENCAO_COMPARACAO.search(pergunta):
        return "comparacao"
    if _RE_INTENCAO_SERIE.search(pergunta):
        return "serie_temporal"
    if _RE_INTENCAO_PROPORCAO.search(pergunta):
        return "proporcao"
    if _RE_INTENCAO_RANKING.search(pergunta):
        return "ranking"
    return None


def operacao_compativel_com_intencao(
    op: Operacao,
    intencao: str | None,
    pergunta: str,
) -> bool:
    """Verifica se o tipo de resultado da operação atende a intenção estrutural."""
    if intencao is None:
        return True
    if intencao == "ranking":
        return op.tipo_resultado in ("ranking", "distribuicao", "tabela") or op.permite_agrupamento
    if intencao == "proporcao":
        if op.tipo_resultado == "proporcao" or op.permite_proporcao:
            return True
        p_norm = _norm(pergunta)
        return any(
            (mn := _norm(m))
            and mn in p_norm
            and any(k in mn for k in ("taxa", "letalidade", "percentual", "proporcao", "mortalidade"))
            for m in op.metricas_suportadas
        )
    if intencao == "comparacao":
        return op.tipo_resultado == "comparacao" or op.permite_comparacao
    if intencao == "serie_temporal":
        return op.tipo_resultado == "serie_temporal" or op.permite_serie
    return True


def _coletar_candidatos(
    pergunta: str,
    op: Operacao,
    spans_slots: list[SpanExtraido],
    mapa_rotulo_param: dict[str, str],
) -> dict[str, list[tuple[Primitivo, int, int]]]:
    candidatos: dict[str, list[tuple[Primitivo, int, int]]] = {k: [] for k in op.parametros}
    spans_alvo_ocupados: list[tuple[int, int]] = []

    def _ordem_parametros() -> list[tuple[str, Parametro]]:
        # Parâmetros de papel "alvo" (numerador de proporção) têm prioridade sobre
        # filtros homólogos do denominador para evitar sobreposição do mesmo trecho.
        alvos = [(n, p) for n, p in op.parametros.items() if p.papel == "alvo"]
        restantes = [(n, p) for n, p in op.parametros.items() if p.papel != "alvo"]
        return alvos + restantes

    spans_ordenados = sorted(
        spans_slots,
        key=lambda sp: (
            0
            if (n := mapa_rotulo_param.get(sp.rotulo)) in op.parametros
            and op.parametros[n].papel == "alvo"
            else 1
        ),
    )
    for sp in spans_ordenados:
        nome = mapa_rotulo_param.get(sp.rotulo)
        if nome is None or nome not in op.parametros:
            continue
        param = op.parametros[nome]
        eh_neg = _tem_negacao_antes(pergunta, sp.inicio)
        if param.apenas_negacao != eh_neg:
            continue
        val = _converter_valor(sp.texto, param, pergunta, sp.inicio, sp.fim)
        if val is not None:
            ini = _inicio_com_negacao(pergunta, sp.inicio) if param.apenas_negacao else sp.inicio
            if param.papel == "alvo":
                spans_alvo_ocupados.append((ini, sp.fim))
            elif spans_alvo_ocupados and any(
                _sobrepoe(ini, sp.fim, a_ini, a_fim) for a_ini, a_fim in spans_alvo_ocupados
            ):
                continue
            candidatos[nome].append((val, ini, sp.fim))

    for nome, param in _ordem_parametros():
        if param.papel == "limite" and param.tipo == "inteiro":
            m_lim = _RE_LIMITE_EXPLICITO.search(pergunta)
            if m_lim:
                bruto_lim = int(m_lim.group(1) or m_lim.group(2))
                try:
                    param.validar_valor(bruto_lim)
                    candidatos[nome].append((bruto_lim, m_lim.start(), m_lim.end()))
                except ValueError:
                    pass
            elif _RE_SUPERLATIVO_SINGULAR.search(pergunta):
                m_sup = _RE_SUPERLATIVO_SINGULAR.search(pergunta)
                assert m_sup is not None
                try:
                    param.validar_valor(1)
                    candidatos[nome].append((1, m_sup.start(), m_sup.end()))
                except ValueError:
                    pass
            continue
        if param.papel == "ordem" and param.enum:
            if _RE_ORDEM_ASC.search(pergunta) and "asc" in param.enum:
                m_ord = _RE_ORDEM_ASC.search(pergunta)
                assert m_ord is not None
                candidatos[nome].append(("asc", m_ord.start(), m_ord.end()))
            elif _RE_ORDEM_DESC.search(pergunta) and "desc" in param.enum:
                m_ord = _RE_ORDEM_DESC.search(pergunta)
                assert m_ord is not None
                candidatos[nome].append(("desc", m_ord.start(), m_ord.end()))
            continue
        if param.enum:
            positivos, negados = _encontrar_ocorrencias_parametro(pergunta, param)
            if param.apenas_negacao:
                for val, neg_ini, fim, _ in negados:
                    if not any(_sobrepoe(neg_ini, fim, c_ini, c_fim) for _, c_ini, c_fim in candidatos[nome]):
                        candidatos[nome].append((val, neg_ini, fim))
            else:
                for val, ini, fim in positivos:
                    if param.papel != "alvo" and any(
                        _sobrepoe(ini, fim, a_ini, a_fim) for a_ini, a_fim in spans_alvo_ocupados
                    ):
                        continue
                    if not any(_sobrepoe(ini, fim, c_ini, c_fim) for _, c_ini, c_fim in candidatos[nome]):
                        candidatos[nome].append((val, ini, fim))
                        if param.papel == "alvo":
                            spans_alvo_ocupados.append((ini, fim))
            continue
        if candidatos[nome]:
            continue
        if param.tipo == "booleano":
            for m in re.finditer(r"\b(true|false)\b", pergunta, flags=re.IGNORECASE):
                if not _tem_negacao_antes(pergunta, m.start()):
                    candidatos[nome].append((m.group(1).lower() == "true", m.start(), m.end()))
        elif param.tipo == "inteiro" and (op.granularidade_temporal == "ano" or nome == "ano"):
            for m in re.finditer(r"\b(19\d{2}|20[0-3]\d)\b", pergunta):
                if _tem_negacao_antes(pergunta, m.start()):
                    continue
                ano = int(m.group(0))
                try:
                    param.validar_valor(ano)
                except ValueError:
                    continue
                candidatos[nome].append((ano, m.start(), m.end()))
    _preencher_limites_idade(pergunta, op, candidatos)
    if spans_alvo_ocupados:
        for nome, param in op.parametros.items():
            if param.papel != "alvo" and candidatos[nome]:
                candidatos[nome] = [
                    it
                    for it in candidatos[nome]
                    if not any(
                        _sobrepoe(it[1], it[2], a_ini, a_fim)
                        for a_ini, a_fim in spans_alvo_ocupados
                    )
                ]
    return candidatos


def extrair_argumentos_fechados(
    pergunta: str,
    op: Operacao,
    spans_slots: list[SpanExtraido],
    mapa_rotulo_param: dict[str, str],
) -> tuple[dict[str, ValorArgumento], list[tuple[int, int]], bool, list[str]]:
    """Converte spans extraídos em argumentos tipados; detecta multiplicidade e faltantes."""
    candidatos = _coletar_candidatos(pergunta, op, spans_slots, mapa_rotulo_param)
    args: dict[str, ValorArgumento] = {}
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
        if (
            not param.multiplo
            and param.tipo == "inteiro"
            and (op.granularidade_temporal == "ano" or nome == "ano")
        ):
            anos_lit = {
                int(m.group(0))
                for m in re.finditer(r"\b(19\d{2}|20[0-3]\d)\b", pergunta)
                if (param.minimo is None or int(m.group(0)) >= param.minimo)
                and (param.maximo is None or int(m.group(0)) <= param.maximo)
            }
            if len(anos_lit) >= 2:
                multiplicidade = True
        if len(distintos) >= 2:
            if param.multiplo:
                args[nome] = [item[0] for item in distintos]
                for _, d_ini, d_fim in distintos:
                    spans_usados.append((d_ini, d_fim))
                continue
            multiplicidade = True
        if not distintos:
            if param.obrigatorio:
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
    intencao = detectar_intencao_estrutural(pergunta)
    compativel = operacao_compativel_com_intencao(op, intencao, pergunta)
    if intencao is not None and not compativel:
        restricoes.append(f"intencao_incompativel:{intencao}")
    if multiplicidade and not op.permite_comparacao:
        restricoes.append("multiplicidade_parametro_escalar")
    if intencao is None and not op.permite_comparacao and not op.permite_serie:
        for m in _RE_METRICA_DERIVADA.finditer(pergunta):
            if _norm(m.group(0)) not in escopo_positivo_operacao(op):
                restricoes.append(f"metrica_derivada:{m.group(0)}")
    for m in _RE_NEGACAO_EXPLICITA.finditer(pergunta):
        restricoes.append(f"negacao_explicita:{m.group(0)}")
    for param in op.parametros.values():
        if param.enum and not param.apenas_negacao:
            _, negados = _encontrar_ocorrencias_parametro(pergunta, param)
            for _, neg_ini, neg_fim, trecho in negados:
                if any(_sobrepoe(neg_ini, neg_fim, u_ini, u_fim) for u_ini, u_fim in spans_usados):
                    continue
                restricoes.append(f"negacao:{trecho}")

    escopo_pos = escopo_positivo_operacao(op)
    for m in _RE_DADOS_PESSOAIS.finditer(pergunta):
        if not _coberto_por_escopo_fixo(m.group(0), escopo_pos):
            restricoes.append(f"dado_pessoal:{m.group(0)}")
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

    shadows_ativos = [(sp.inicio, sp.fim) for sp in spans_shadow if sp.score >= score_shadow_min]
    for m in _RE_RECORTE_DEMOGRAFICO.finditer(pergunta):
        if any(_sobrepoe(m.start(), m.end(), u_ini, u_fim) for u_ini, u_fim in spans_usados):
            continue
        if any(_sobrepoe(m.start(), m.end(), s_ini, s_fim) for s_ini, s_fim in shadows_ativos):
            continue
        if not _coberto_por_escopo_fixo(m.group(0), escopo_pos):
            restricoes.append(f"recorte_demografico:{m.group(0)}")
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

    aceita_tempo_relativo = op.tipo_resultado == "serie_temporal" or op.permite_serie
    if faltantes or (not aceita_tempo_relativo and _RE_TEMPO_RELATIVO.search(pergunta)):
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
