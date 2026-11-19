"""Módulo de rastreamento de estado conversacional e herança de filtros (epidemai.estado_conversacional).

Permite a continuidade de diálogos analíticos epidemiológicos através da
identificação de elipses conversacionais e mescla determinística de filtros.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import re
from threading import Lock
from typing import Any

from epidemai.extrasor_slots import normalizar_texto as _norm
from epidemai.resolvedor import (
    _empacotar_spec_compat,
    dividir_oracoes,
    resolver_consulta_analitica,
)
from epidemai.parametrizacao import parametrizar_span
from epidemai.campos_ativos import Filtros, Periodo
from epidemai.intencao import medida_de, spec_de_campos_ativos
from epidemai.query_spec import QuerySpec
from epidemai.vocabulario import DimensaoID, Escopo, MetricaID, Ordenacao

# Cache LRU do resolver por texto: o replay do histórico reavalia cada turno a cada
# requisição e compilar a consulta é determinístico, então o resultado é
# reutilizado. O cache devolve SEMPRE uma cópia profunda — os objetos em cache
# nunca são expostos a mutação externa.
_CACHE_RESOLVER: OrderedDict[str, tuple[QuerySpec | None, list[str], str | None]] = OrderedDict()
_CACHE_LIMITE = 256
_CACHE_RESOLVER_LOCK = Lock()


def _resolver_com_cache(texto: str) -> tuple[QuerySpec | None, list[str], str | None]:
    with _CACHE_RESOLVER_LOCK:
        if texto in _CACHE_RESOLVER:
            _CACHE_RESOLVER.move_to_end(texto)
            resultado = _CACHE_RESOLVER[texto]
        else:
            resultado = None
    if resultado is None:
        calculado = resolver_consulta_analitica(texto)
        with _CACHE_RESOLVER_LOCK:
            # Outra requisição pode ter publicado o mesmo texto durante o cálculo.
            if texto in _CACHE_RESOLVER:
                _CACHE_RESOLVER.move_to_end(texto)
                resultado = _CACHE_RESOLVER[texto]
            else:
                if len(_CACHE_RESOLVER) >= _CACHE_LIMITE:
                    _CACHE_RESOLVER.popitem(last=False)
                _CACHE_RESOLVER[texto] = resultado = calculado
    spec, sobras, erro = resultado
    return (
        spec.model_copy(deep=True) if spec is not None else None,
        list(sobras),
        erro,
    )


@dataclass
class ContextoAtivo:
    """Representa os filtros e parâmetros analíticos ativos acumulados no diálogo."""

    filtros: Filtros = field(default_factory=Filtros)
    metrica: MetricaID = MetricaID.CASOS_NOTIFICADOS
    dimensoes: list[DimensaoID] = field(default_factory=list)
    ordenacao: Ordenacao | None = None
    limite: int | None = None

    @property
    def bairros(self) -> list[str]:
        return self.filtros.bairros

    @property
    def sexo(self) -> str | None:
        return self.filtros.sexo

    @property
    def idade_anos(self) -> int | None:
        return self.filtros.idade_anos

    @property
    def idade_min(self) -> int | None:
        return self.filtros.idade_min

    @property
    def idade_max(self) -> int | None:
        return self.filtros.idade_max

    @property
    def faixa_etaria(self) -> str | None:
        return self.filtros.faixa_etaria

    @property
    def anos_epi(self) -> list[int]:
        return self.filtros.anos_epi

    @property
    def gravidade(self) -> list[str]:
        return self.filtros.gravidade

    @property
    def classi_fin(self) -> list[int]:
        return self.filtros.classi_fin

    @property
    def periodo(self) -> Periodo | None:
        return self.filtros.periodo


def _metrica_de_medida(medida: Any) -> MetricaID:
    for m in MetricaID:
        try:
            if medida_de(m) == medida:
                return m
        except Exception:
            pass
    return MetricaID.CASOS_NOTIFICADOS


def _estender_ints_condicao(destino: list[int], cond: Any) -> None:
    """Extrai valores inteiros de condição '=' ou 'em' para a lista destino."""
    if cond.operador == "em" and isinstance(cond.valor, list):
        destino.extend(int(x) for x in cond.valor)
    elif cond.operador in ("=", "==") and cond.valor is not None:
        destino.append(int(cond.valor))


def _estender_strs_condicao(destino: list[str], cond: Any) -> None:
    """Extrai valores string de condição '=' ou 'em' para a lista destino."""
    if cond.operador == "em" and isinstance(cond.valor, list):
        destino.extend(str(x) for x in cond.valor)
    elif cond.operador in ("=", "==") and cond.valor is not None:
        destino.append(str(cond.valor))


def _extrair_filtros_basicos_condicoes(condicoes: list) -> tuple[list[int], list[str], list[int], list[str], str | None]:
    anos_epi: list[int] = []
    bairros: list[str] = []
    classi_fin: list[int] = []
    gravidade: list[str] = []
    sexo: str | None = None
    gravidade_map = {"UTI": "uti", "HOSPITAL": "internacao"}

    for c in condicoes:
        campo = c.campo.strip().lower()
        if campo == "ano_epi":
            _estender_ints_condicao(anos_epi, c)
        elif campo in ("bairro", "bairro_ref"):
            _estender_strs_condicao(bairros, c)
        elif campo in ("classi_fin", "classificacao"):
            _estender_ints_condicao(classi_fin, c)
        elif c.campo in gravidade_map and c.valor == 1 and gravidade_map[c.campo] not in gravidade:
            gravidade.append(gravidade_map[c.campo])
        elif c.campo == "SUPORT_VEN" and "ventilacao" not in gravidade:
            gravidade.append("ventilacao")
        elif campo == "sexo" and c.operador in ("=", "==") and c.valor is not None:
            sexo = str(c.valor).strip().upper()
    return anos_epi, bairros, classi_fin, gravidade, sexo


def _idade_de_spec(idade) -> tuple[str | None, int | None, int | None, int | None]:
    faixa_etaria = idade_anos = idade_min = idade_max = None
    if idade is None:
        return faixa_etaria, idade_anos, idade_min, idade_max
    op, val, val_ate, unid = idade.operador, idade.valor, idade.valor_ate, idade.unidade
    if op == "menor" and val == 2 and unid == "anos":
        faixa_etaria = "menor_2"
    elif op == "maior_igual" and val == 60 and unid == "anos":
        faixa_etaria = "idoso_60_mais"
    elif op == "exato":
        idade_anos = val
    elif op == "entre":
        idade_min, idade_max = val, val_ate
    elif op == "maior_igual":
        idade_min = val
    elif op == "menor_igual":
        idade_max = val
    elif op == "maior":
        idade_min = val + 1
    elif op == "menor":
        idade_max = val - 1
    return faixa_etaria, idade_anos, idade_min, idade_max


def _contexto_de_spec(spec: QuerySpec) -> ContextoAtivo:
    """Reconstrói ContextoAtivo a partir de QuerySpec."""
    if hasattr(spec.filtros, "_f") and isinstance(spec.filtros._f, Filtros):
        filtros = spec.filtros._f.model_copy(deep=True)
    else:
        condicoes = spec.filtros if isinstance(spec.filtros, list) else list(spec.filtros)
        anos_epi, bairros, classi_fin, gravidade, sexo = _extrair_filtros_basicos_condicoes(condicoes)
        faixa_etaria, idade_anos, idade_min, idade_max = _idade_de_spec(spec.idade)
        periodo: Periodo | None = None
        if spec.tempo is not None and spec.tempo.de is not None and spec.tempo.ate is not None:
            base = "sintomas" if spec.tempo.campo == "DT_SIN_PRI" else "notificacao"
            periodo = Periodo(de=spec.tempo.de, ate=spec.tempo.ate, base=base)
        filtros = Filtros(
            anos_epi=anos_epi,
            periodo=periodo,
            bairros=bairros,
            classi_fin=classi_fin,
            gravidade=gravidade,
            sexo=sexo,  # type: ignore[arg-type]
            faixa_etaria=faixa_etaria,  # type: ignore[arg-type]
            idade_anos=idade_anos,
            idade_min=idade_min,
            idade_max=idade_max,
        )

    if hasattr(spec, "_metrica") and isinstance(spec._metrica, MetricaID):
        metrica = spec._metrica
    elif hasattr(spec, "metrica") and isinstance(spec.metrica, MetricaID):
        metrica = spec.metrica
    else:
        metrica = _metrica_de_medida(spec.medida)

    dimensoes: list[DimensaoID] = []
    for d in spec.dimensoes:
        if isinstance(d, DimensaoID):
            dimensoes.append(d)
        else:
            try:
                dimensoes.append(DimensaoID(getattr(d, "campo", str(d))))
            except ValueError:
                pass
    return ContextoAtivo(filtros=filtros, metrica=metrica, dimensoes=dimensoes, ordenacao=spec.ordenacao, limite=spec.limite)


def _contexto_de_consulta(consulta: QuerySpec) -> ContextoAtivo:
    return _contexto_de_spec(consulta)


def _materializar_spec(contexto: ContextoAtivo) -> QuerySpec:
    spec = spec_de_campos_ativos(
        filtros=contexto.filtros,
        metrica=contexto.metrica,
        dimensoes=contexto.dimensoes,
        ordenacao=contexto.ordenacao,
        limite=contexto.limite,
        escopo=Escopo(agravo="SRAG", territorio="Mossoró", fonte="2A"),
    )
    return _empacotar_spec_compat(spec, contexto.metrica, contexto.filtros)


def detectar_elipse(texto: str) -> bool:
    """Detecta se uma pergunta é uma elipse ou continuidade conversacional.

    Identifica conectivos elípticos iniciais ("E no...", "E mulheres?"),
    expressões de continuidade/confirmação ("Em todos os anos...", "Tem algum?")
    ou fragmentos curtos sem pronome interrogativo completo.
    """
    if not texto or not texto.strip():
        return False

    t = texto.strip()
    t_norm = _norm(t)
    if not t_norm:
        return False

    # 0. Perguntas clínicas, profiláticas, terapêuticas ou conceituais abertas
    # NÃO são elipses analíticas de dados, mesmo após turnos quantitativos.
    if re.search(
        r"\b(como\s+(prevenir|tratar|evitar|fazer|coletar|identificar)|"
        r"sintomas?|sinais\s+de\s+alerta|protocol\w*|diretri\w*|o\s+que\s+diz|"
        r"o\s+que\s+fazer|quem\s+deve|preven\w*|prevenir|tratament\w*|tratar|"
        r"medicament\w*|remedio\w*|conduta|manejo\s+clinico|isolament\w*|quarenten\w*)\b",
        t_norm,
    ):
        return False

    # Rejeita follow-ups conversacionais genéricos de ampliação ("Mais alguma coisa?", "Mas algum coisa?", "Algo mais?")
    if re.search(
        r"^\s*(?:e\s+|mas\s+|mas\s+e\s+|alem\s+disso\s+)?(?:mais\s+(?:algum[ao]?\s+)?coisa|mas\s+algum[ao]?\s+coisa|algo\s+mais|mais\s+algo|algum[ao]?\s+outr[ao]\s+coisa)\s*$",
        t_norm,
    ):
        return False

    # 1. Conectivos explícitos no início (ex: "E mulheres?", "E no Centro?", "E em 2024?")
    # Rejeita se o conectivo for seguido por interrogativas abertas não quantitativas (ex: "E como...", "E quais...", "E o que...")
    if re.search(r"^\s*(e|mas|mas\s+e|alem\s+disso|entao|ja)\b", t_norm):
        if re.search(
            r"^\s*(e|mas|mas\s+e|alem\s+disso|entao|ja)\s+"
            r"(como|o\s+que|quem|onde|quando|por\s*que|porque|quais\b|qual\s+(?!(o\s+)?(total|numero|quantidade|taxa|letalidade|mortalidade)))\b",
            t_norm,
        ):
            return False
        return True

    # 2. Marcadores de continuidade / confirmação / escopo temporal amplo
    padroes_continuidade = [
        r"\b(em\s+)?todos\s+os\s+anos\b",
        r"\b(em\s+)?qualquer\s+ano\b",
        r"\btodo\s+ano\b",
        r"\btodo\s+o\s+periodo\b",
        r"\bserie\s+historica\b",
        r"\b(tem|ha|existe)\s+algum\b",
        r"\bnao\s+(ha|tem)\s+nenhum\b",
        r"\bnenhum\s+caso\b",
        r"\bnenhum\b",
        r"\bnem\s+um\b",
    ]
    for p in padroes_continuidade:
        if re.search(p, t_norm):
            return True

    # 3/4. Fragmentos curtos SEM conteúdo analítico próprio são elipses de
    # continuidade. Textos que carregam métrica/interrogativa próprios (ex:
    # "Em 2023 quantos casos de SRAG houve?", "obitos em 2023?") são perguntas
    # completas — tratá-los como elipse herdaria silenciosamente filtros
    # antigos e responderia uma coorte errada.
    tem_conteudo_analitico = bool(
        re.search(
            r"\b(casos?|obitos?|mortes?|letalidade|mortalidade|interna\w*|hospital\w*|"
            r"uti|srag|notificad\w*|taxa|incidencia)\b",
            t_norm,
        )
    )
    if tem_conteudo_analitico:
        return False

    # 3. Perguntas curtas fragmentárias iniciadas por preposições
    if len(t) < 80 and re.search(
        r"^\s*(no|na|em|de|para|com|so|so\s+no|so\s+na|apenas|apenas\s+no|apenas\s+na)\b",
        t_norm,
    ):
        return True

    # 4. Perguntas muito curtas (< 30 chars) que não iniciam com interrogativas completas
    interrogativas_completas = (
        r"^\s*(quant[oa]s?|qual|quais|onde|quando|por\s*que|como|"
        r"mostr[ea]|mostre|listar?|inform[ea]|informar?|dig[ae]|dizer|calcule|calcular)\b"
    )
    if len(t) < 30 and not re.search(interrogativas_completas, t_norm):
        return True

    return False


def _eh_consulta_analitica(texto: str, consulta: QuerySpec | None) -> bool:
    """Verifica se uma consulta contém conteúdo analítico relevante para fixar contexto."""
    if consulta is None:
        return False

    from .padroes_consulta import tem_intencao_conceitual_ou_documental, _PADROES_DADOS

    t_norm = _norm(texto)
    tem_dados = any(re.search(p, t_norm) for p in _PADROES_DADOS)
    if tem_intencao_conceitual_ou_documental(texto) and not tem_dados:
        return False

    tem_filtros = bool(consulta.filtros or consulta.idade is not None or consulta.tempo is not None or consulta.dimensoes)
    if tem_filtros:
        return True

    termos_analiticos = (
        "caso", "casos", "obito", "obitos", "morte", "mortes", "letalidade",
        "interna", "hospital", "uti", "ventilacao", "respirador",
        "quantos", "quantas", "taxa", "incidencia", "pico"
    )
    return any(re.search(r"\b" + re.escape(termo), t_norm) for termo in termos_analiticos)


def _mesclar_idade_contexto(
    ctx_atual: ContextoAtivo | None,
    contexto: ContextoAtivo,
) -> tuple[int | None, int | None, int | None, str | None]:
    """Seleciona filtros etários da consulta atual ou herda do contexto."""
    tem_idade = ctx_atual and (
        ctx_atual.filtros.idade_anos is not None
        or ctx_atual.filtros.idade_min is not None
        or ctx_atual.filtros.idade_max is not None
        or ctx_atual.filtros.faixa_etaria is not None
    )
    fonte = ctx_atual if (tem_idade and ctx_atual is not None) else contexto
    return (
        fonte.filtros.idade_anos,
        fonte.filtros.idade_min,
        fonte.filtros.idade_max,
        fonte.filtros.faixa_etaria,
    )


def _mesclar_tempo_contexto(
    t_norm: str,
    ctx_atual: ContextoAtivo | None,
    contexto: ContextoAtivo,
) -> tuple[list[int], Any]:
    """Seleciona anos epidemiológicos ou período ativo respeitando comandos de limpeza."""
    limpar_anos = bool(
        re.search(
            r"\b(em\s+)?todos\s+os\s+anos\b|\b(em\s+)?qualquer\s+ano\b|\btodo\s+ano\b|\bserie\s+historica\b|\btodo\s+o\s+periodo\b",
            t_norm,
        )
    )
    if limpar_anos:
        return [], None
    if ctx_atual and ctx_atual.filtros.periodo is not None:
        return [], ctx_atual.filtros.periodo
    if ctx_atual and ctx_atual.filtros.anos_epi:
        return list(ctx_atual.filtros.anos_epi), None
    return list(contexto.filtros.anos_epi), contexto.filtros.periodo


def _aplicar_merge(
    texto: str,
    contexto: ContextoAtivo,
    _analise=None,
) -> tuple[QuerySpec | None, list[str], str | None]:
    """Mescla deterministicamente a consulta do texto atual com o contexto ativo."""
    parametros = (_analise.parametros(texto, True) if _analise is not None
                  else parametrizar_span(texto, permitir_elipse=True))
    if parametros.erro:
        return None, parametros.dominios_nao_suportados or parametros.sobras, parametros.erro
    # A análise elíptica integral já validou estes mesmos slots. Resolver de
    # novo no modo normal e reidentificar métrica só repetia a gramática.
    ctx_atual = ContextoAtivo(
        filtros=parametros.filtros.model_copy(deep=True),
        metrica=parametros.metrica or contexto.metrica,
        dimensoes=list(parametros.dimensoes),
        ordenacao=parametros.ordenacao.model_copy(deep=True) if parametros.ordenacao else None,
        limite=parametros.limite,
    )
    t_norm = _norm(texto)

    bairros = list(ctx_atual.filtros.bairros) if (ctx_atual and ctx_atual.filtros.bairros) else list(contexto.filtros.bairros)
    sexo = ctx_atual.filtros.sexo if (ctx_atual and ctx_atual.filtros.sexo is not None) else contexto.filtros.sexo
    idade_anos, idade_min, idade_max, faixa_etaria = _mesclar_idade_contexto(ctx_atual, contexto)
    anos_epi, periodo = _mesclar_tempo_contexto(t_norm, ctx_atual, contexto)
    classi_fin = list(ctx_atual.filtros.classi_fin) if (ctx_atual and ctx_atual.filtros.classi_fin) else list(contexto.filtros.classi_fin)
    gravidade = list(ctx_atual.filtros.gravidade) if (ctx_atual and ctx_atual.filtros.gravidade) else list(contexto.filtros.gravidade)
    metrica = parametros.metrica or contexto.metrica

    fonte_dim = ctx_atual if (ctx_atual and ctx_atual.dimensoes) else contexto
    dimensoes = list(fonte_dim.dimensoes)
    ordenacao = fonte_dim.ordenacao
    limite = fonte_dim.limite

    if not dimensoes and ordenacao and ordenacao.campo not in {"valor", "numerador", "denominador"}:
        ordenacao = None

    filtros = Filtros(
        anos_epi=anos_epi,
        periodo=periodo,
        bairros=bairros,
        classi_fin=classi_fin,
        gravidade=gravidade,
        sexo=sexo,
        faixa_etaria=faixa_etaria,
        idade_anos=idade_anos,
        idade_min=idade_min,
        idade_max=idade_max,
    )

    ctx_mesclado = ContextoAtivo(
        filtros=filtros,
        metrica=metrica,
        dimensoes=dimensoes,
        ordenacao=ordenacao,
        limite=limite,
    )
    spec = _materializar_spec(ctx_mesclado)
    return spec, [], None


@dataclass(frozen=True)
class ResultadoMescla:
    spec: QuerySpec | None = None
    sobras: list[str] = field(default_factory=list)
    eh_elipse: bool = False
    eh_continuacao: bool = False

    def __init__(
        self,
        spec: QuerySpec | None = None,
        sobras: list[str] | None = None,
        eh_elipse: bool = False,
        eh_continuacao: bool = False,
        consulta: QuerySpec | None = None,
    ):
        object.__setattr__(self, "spec", spec if spec is not None else consulta)
        object.__setattr__(self, "sobras", list(sobras or []))
        object.__setattr__(self, "eh_elipse", eh_elipse)
        object.__setattr__(self, "eh_continuacao", eh_continuacao)

    @property
    def consulta(self) -> QuerySpec | None:
        return self.spec


def tem_escopo_explicito(consulta: QuerySpec | None) -> bool:
    """Verifica se a consulta carrega escopo/filtros explícitos próprios."""
    if consulta is None:
        return False
    if hasattr(consulta.filtros, "_f") and isinstance(consulta.filtros._f, Filtros):
        f = consulta.filtros._f
        return bool(
            f.bairros
            or f.sexo is not None
            or f.anos_epi
            or f.periodo is not None
            or f.classi_fin
            or f.gravidade
            or f.faixa_etaria is not None
            or f.idade_anos is not None
            or f.idade_min is not None
            or f.idade_max is not None
        )
    return bool(consulta.filtros or consulta.idade is not None or consulta.tempo is not None)


def detectar_continuacao_analitica(
    pergunta: str,
    consulta_atual: QuerySpec | None,
    contexto: ContextoAtivo | None,
) -> bool:
    """Detecta se uma pergunta completa dá continuidade analítica herdando o recorte anterior."""
    if contexto is None or consulta_atual is None:
        return False
    if detectar_elipse(pergunta):
        return False

    from .padroes_consulta import tem_intencao_conceitual_ou_documental

    if tem_intencao_conceitual_ou_documental(pergunta):
        return False

    if tem_escopo_explicito(consulta_atual):
        return False

    if consulta_atual.dimensoes:
        return True
    return _eh_consulta_analitica(pergunta, consulta_atual)


def _herdar_escopo(consulta_atual: QuerySpec, contexto: ContextoAtivo) -> QuerySpec:
    """Herda o recorte demográfico/territorial/temporal do contexto, limpando conflitos com dimensões."""
    ctx_atual = _contexto_de_spec(consulta_atual)
    dimensoes = list(ctx_atual.dimensoes)

    if DimensaoID.BAIRRO in dimensoes:
        bairros: list[str] = []
    else:
        bairros = list(contexto.filtros.bairros)

    if DimensaoID.SEXO in dimensoes:
        sexo = None
    else:
        sexo = contexto.filtros.sexo

    if DimensaoID.ANO_EPI in dimensoes:
        anos_epi: list[int] = []
        periodo = None
    else:
        anos_epi = list(contexto.filtros.anos_epi)
        periodo = contexto.filtros.periodo

    if DimensaoID.CLASSI_FIN in dimensoes:
        classi_fin: list[int] = []
    else:
        classi_fin = list(contexto.filtros.classi_fin)

    gravidade = list(contexto.filtros.gravidade)
    faixa_etaria = contexto.filtros.faixa_etaria
    idade_anos = contexto.filtros.idade_anos
    idade_min = contexto.filtros.idade_min
    idade_max = contexto.filtros.idade_max

    filtros = Filtros(
        anos_epi=anos_epi,
        periodo=periodo,
        bairros=bairros,
        classi_fin=classi_fin,
        gravidade=gravidade,
        sexo=sexo,
        faixa_etaria=faixa_etaria,
        idade_anos=idade_anos,
        idade_min=idade_min,
        idade_max=idade_max,
    )

    metrica = ctx_atual.metrica or contexto.metrica

    ctx_herdado = ContextoAtivo(
        filtros=filtros,
        metrica=metrica,
        dimensoes=dimensoes,
        ordenacao=ctx_atual.ordenacao,
        limite=ctx_atual.limite,
    )
    return _materializar_spec(ctx_herdado)


def _atualizar_contexto_clausula(
    cl: str,
    contexto: ContextoAtivo | None,
    _analise=None,
) -> tuple[ContextoAtivo | None, bool]:
    """Processa uma cláusula do histórico e informa se o turno encontrou novo contexto."""
    from .padroes_consulta import _PADROES_DADOS, tem_intencao_conceitual_ou_documental

    cl_norm = _norm(cl)
    if tem_intencao_conceitual_ou_documental(cl) and not any(
        re.search(p, cl_norm) for p in _PADROES_DADOS
    ):
        return contexto, False

    if contexto is None:
        consulta, sobras, _ = (_analise.resolver(cl) if _analise is not None else _resolver_com_cache(cl))
        if consulta is not None and not sobras and _eh_consulta_analitica(cl, consulta):
            return _contexto_de_spec(consulta), True
        return contexto, False

    if detectar_elipse(cl):
        consulta, sobras, _ = (_aplicar_merge(cl, contexto, _analise) if _analise is not None else _aplicar_merge(cl, contexto))
        if consulta is not None and not sobras:
            return _contexto_de_spec(consulta), True
        return None, False

    consulta, sobras, _ = (_analise.resolver(cl) if _analise is not None else _resolver_com_cache(cl))
    if consulta is not None and not sobras:
        if detectar_continuacao_analitica(cl, consulta, contexto):
            return _contexto_de_spec(_herdar_escopo(consulta, contexto)), True
        if _eh_consulta_analitica(cl, consulta):
            return _contexto_de_spec(consulta), True
    return None, False


def extrair_contexto_ativo(historico: list[dict[str, str]] | None) -> ContextoAtivo | None:
    return _extrair_contexto(historico)


def _extrair_contexto(historico, _analise=None):
    """Extrai deterministicamente o contexto analítico ativo reconstruído a partir do histórico."""
    if not historico:
        return None

    contexto: ContextoAtivo | None = None
    # Limita o replay aos últimos 12 turnos de usuário para evitar degradação em conversas longas
    mensagens_usuario = [m for m in historico if m.get("role") == "user"][-12:]
    for msg in mensagens_usuario:
        texto = msg.get("content", "").strip()
        if not texto:
            continue

        for cl in dividir_oracoes(texto):
            if not cl:
                continue
            contexto, atualizado = (_atualizar_contexto_clausula(cl, contexto, _analise)
                                    if _analise is not None else _atualizar_contexto_clausula(cl, contexto))
            if atualizado:
                break

    return contexto


# Mapa de patógenos respiratórios com capítulo próprio no corpus e termos centrais.
# As chaves já estão na forma normalizada por `extrasor_slots.normalizar_texto`
# (sem acento, pontuação virou espaço): "covid-19" chega como "covid 19".
_MAPA_SRAG_ESPECIFICO = {
    "covid": "COVID-19", "covid 19": "COVID-19", "covid19": "COVID-19",
    "coronavirus": "COVID-19", "sarscov2": "COVID-19", "sars cov 2": "COVID-19",
    "influenza": "Influenza", "gripe": "Influenza",
    "h1n1": "Influenza", "h3n2": "Influenza", "flurona": "Influenza",
    "srag": "SRAG", "sivep": "SRAG", "sindrome respiratoria": "SRAG",
}


def extrair_topico_ativo(historico: list[dict[str, str]] | None) -> str:
    """Retorna o patógeno/agravo em foco no histórico, ou "SRAG" como padrão.

    Analisa APENAS mensagens com role == "user" em ordem cronológica.
    Usa _norm (normalização de extrasor_slots) já presente no módulo;
    importa os dicionários canônicos de padroes_consulta via import lazy (dentro
    da função).

    A menção mais recente prevalece: uma troca explícita de agravo
    ("E na dengue?") atualiza o tópico, e uma volta a SRAG ("Voltando a SRAG")
    retorna ao domínio padrão. Se múltiplos agravos forem citados na mesma
    frase, o último mencionado no texto é o selecionado.
    """
    from .padroes_consulta import _OUTROS_AGRAVOS

    if not historico:
        return "SRAG"

    topico = "SRAG"
    for msg in historico:
        if msg.get("role") != "user":
            continue
        texto = _norm(msg.get("content") or "")
        if not texto:
            continue

        ultimo_pos = -1
        novo_topico = None

        for chave, entidade in _MAPA_SRAG_ESPECIFICO.items():
            for m in re.finditer(rf"\b{re.escape(chave)}\b", texto):
                if m.start() > ultimo_pos:
                    ultimo_pos = m.start()
                    novo_topico = entidade

        for chave in _OUTROS_AGRAVOS:
            for m in re.finditer(rf"\b{re.escape(chave)}\b", texto):
                if m.start() > ultimo_pos:
                    ultimo_pos = m.start()
                    novo_topico = chave.title()

        if novo_topico:
            topico = novo_topico

    return topico


def resolver_turno_com_historico(
    pergunta_atual: str,
    historico: list[dict[str, str]] | None,
) -> ResultadoMescla:
    return _resolver_turno(pergunta_atual, historico)


def _resolver_turno(pergunta_atual, historico, _analise=None):
    """Resolve o turno atual considerando histórico, elipses e continuidade analítica."""
    contexto = (_analise.contexto(historico) if _analise is not None else extrair_contexto_ativo(historico))

    from .padroes_consulta import _PADROES_DADOS

    t_norm = _norm(pergunta_atual)
    tem_dados = any(re.search(p, t_norm) for p in _PADROES_DADOS)

    # Se não há contexto analítico prévio e a pergunta atual não possui padrão de dados analíticos,
    # não é elipse nem continuação e não há necessidade de resolver QuerySpec pesado.
    if contexto is None and not tem_dados:
        return ResultadoMescla(
            spec=None,
            sobras=[],
            eh_elipse=False,
            eh_continuacao=False,
        )

    consulta_atual, sobras_atual, _ = (_analise.resolver(pergunta_atual)
        if _analise is not None else _resolver_com_cache(pergunta_atual))

    if contexto is None:
        return ResultadoMescla(
            spec=consulta_atual,
            sobras=sobras_atual,
            eh_elipse=False,
            eh_continuacao=False,
        )

    if detectar_elipse(pergunta_atual):
        spec_m, sobras_m, _ = (_aplicar_merge(pergunta_atual, contexto, _analise)
            if _analise is not None else _aplicar_merge(pergunta_atual, contexto))
        return ResultadoMescla(
            spec=spec_m,
            sobras=sobras_m,
            eh_elipse=True,
            eh_continuacao=False,
        )

    if detectar_continuacao_analitica(pergunta_atual, consulta_atual, contexto):
        if sobras_atual:
            return ResultadoMescla(
                spec=None,
                sobras=sobras_atual,
                eh_elipse=False,
                eh_continuacao=True,
            )
        spec_herdado = _herdar_escopo(consulta_atual, contexto)
        return ResultadoMescla(
            spec=spec_herdado,
            sobras=[],
            eh_elipse=False,
            eh_continuacao=True,
        )

    return ResultadoMescla(
        spec=consulta_atual,
        sobras=sobras_atual,
        eh_elipse=False,
        eh_continuacao=False,
    )


def mesclar_filtros_com_historico(
    pergunta_atual: str,
    historico: list[dict[str, str]] | None,
) -> tuple[QuerySpec | None, list[str], bool]:
    """Mescla a pergunta atual com os filtros ativos extraídos do histórico (wrapper de compatibilidade)."""
    res = resolver_turno_com_historico(pergunta_atual, historico)
    return res.spec, res.sobras, (res.eh_elipse or res.eh_continuacao)
