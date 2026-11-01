"""Módulo de rastreamento de estado conversacional e herança de filtros (epidemai.estado_conversacional).

Permite a continuidade de diálogos analíticos epidemiológicos através da
identificação de elipses conversacionais e mescla determinística de filtros.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import re
from typing import Any

from epidemai.extrasor_slots import normalizar_texto as _norm
from epidemai.resolvedor import (
    QuerySpecCompat,
    _DimensaoCompat,
    _FiltrosCompat,
    dividir_oracoes,
    resolver_consulta_analitica,
)
from epidemai.semantica import obter_classificador_semantico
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


def _resolver_com_cache(texto: str) -> tuple[QuerySpec | None, list[str], str | None]:
    if texto in _CACHE_RESOLVER:
        _CACHE_RESOLVER.move_to_end(texto)
        spec, sobras, erro = _CACHE_RESOLVER[texto]
    else:
        spec, sobras, erro = resolver_consulta_analitica(texto)
        if len(_CACHE_RESOLVER) >= _CACHE_LIMITE:
            _CACHE_RESOLVER.popitem(last=False)
        _CACHE_RESOLVER[texto] = (spec, sobras, erro)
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


def _contexto_de_spec(spec: QuerySpec) -> ContextoAtivo:
    """Reconstrói ContextoAtivo a partir de QuerySpec."""
    # 1. Filtros
    if hasattr(spec.filtros, "_f") and isinstance(spec.filtros._f, Filtros):
        filtros = spec.filtros._f.model_copy(deep=True)
    else:
        anos_epi: list[int] = []
        bairros: list[str] = []
        classi_fin: list[int] = []
        gravidade: list[str] = []
        sexo: str | None = None

        condicoes = spec.filtros if isinstance(spec.filtros, list) else list(spec.filtros)
        for c in condicoes:
            campo = c.campo.strip().lower()
            if campo == "ano_epi":
                if c.operador == "em" and isinstance(c.valor, list):
                    anos_epi.extend([int(x) for x in c.valor])
                elif c.operador in ("=", "==") and c.valor is not None:
                    anos_epi.append(int(c.valor))
            elif campo in ("bairro", "bairro_ref"):
                if c.operador == "em" and isinstance(c.valor, list):
                    bairros.extend([str(x) for x in c.valor])
                elif c.operador in ("=", "==") and c.valor is not None:
                    bairros.append(str(c.valor))
            elif campo in ("classi_fin", "classificacao"):
                if c.operador == "em" and isinstance(c.valor, list):
                    classi_fin.extend([int(x) for x in c.valor])
                elif c.operador in ("=", "==") and c.valor is not None:
                    classi_fin.append(int(c.valor))
            elif c.campo == "UTI" and c.valor == 1:
                if "uti" not in gravidade:
                    gravidade.append("uti")
            elif c.campo == "HOSPITAL" and c.valor == 1:
                if "internacao" not in gravidade:
                    gravidade.append("internacao")
            elif c.campo == "SUPORT_VEN":
                if "ventilacao" not in gravidade:
                    gravidade.append("ventilacao")
            elif campo == "sexo" and c.operador in ("=", "==") and c.valor is not None:
                sexo = str(c.valor).strip().upper()

        faixa_etaria: str | None = None
        idade_anos: int | None = None
        idade_min: int | None = None
        idade_max: int | None = None
        if spec.idade is not None:
            if spec.idade.operador == "menor" and spec.idade.valor == 2 and spec.idade.unidade == "anos":
                faixa_etaria = "menor_2"
            elif spec.idade.operador == "maior_igual" and spec.idade.valor == 60 and spec.idade.unidade == "anos":
                faixa_etaria = "idoso_60_mais"
            elif spec.idade.operador == "exato":
                idade_anos = spec.idade.valor
            elif spec.idade.operador == "entre":
                idade_min = spec.idade.valor
                idade_max = spec.idade.valor_ate
            elif spec.idade.operador == "maior_igual":
                idade_min = spec.idade.valor
            elif spec.idade.operador == "menor_igual":
                idade_max = spec.idade.valor
            elif spec.idade.operador == "maior":
                idade_min = spec.idade.valor + 1
            elif spec.idade.operador == "menor":
                idade_max = spec.idade.valor - 1

        periodo: Periodo | None = None
        if spec.tempo is not None and (spec.tempo.de is not None or spec.tempo.ate is not None):
            base = "sintomas" if spec.tempo.campo == "DT_SIN_PRI" else "notificacao"
            if spec.tempo.de is not None and spec.tempo.ate is not None:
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

    # 2. Métrica
    if hasattr(spec, "_metrica") and isinstance(spec._metrica, MetricaID):
        metrica = spec._metrica
    elif hasattr(spec, "metrica") and isinstance(spec.metrica, MetricaID):
        metrica = spec.metrica
    else:
        metrica = _metrica_de_medida(spec.medida)

    # 3. Dimensões
    dimensoes: list[DimensaoID] = []
    for d in spec.dimensoes:
        if isinstance(d, DimensaoID):
            dimensoes.append(d)
        else:
            campo = getattr(d, "campo", str(d))
            try:
                dimensoes.append(DimensaoID(campo))
            except ValueError:
                pass

    return ContextoAtivo(
        filtros=filtros,
        metrica=metrica,
        dimensoes=dimensoes,
        ordenacao=spec.ordenacao,
        limite=spec.limite,
    )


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
    dimensoes_compat = [_DimensaoCompat(campo=d.campo, granularidade=d.granularidade) for d in spec.dimensoes]
    filtros_compat = _FiltrosCompat(spec.filtros, contexto.filtros)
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
    spec_compat._metrica = contexto.metrica
    spec_compat._filtros_compat = filtros_compat
    return spec_compat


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

    from .roteador import tem_intencao_conceitual_ou_documental, _PADROES_DADOS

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


def _aplicar_merge(
    texto: str,
    contexto: ContextoAtivo,
) -> tuple[QuerySpec | None, list[str], str | None]:
    """Mescla deterministicamente a consulta do texto atual com o contexto ativo."""
    consulta_atual, dominios_proibidos, erro = _resolver_com_cache(texto)
    if dominios_proibidos:
        return None, dominios_proibidos, erro

    ctx_atual = _contexto_de_spec(consulta_atual) if consulta_atual is not None else None
    t_norm = _norm(texto)

    # 1. Bairros
    if ctx_atual and ctx_atual.filtros.bairros:
        bairros = list(ctx_atual.filtros.bairros)
    else:
        bairros = list(contexto.filtros.bairros)

    # 2. Sexo
    if ctx_atual and ctx_atual.filtros.sexo is not None:
        sexo = ctx_atual.filtros.sexo
    else:
        sexo = contexto.filtros.sexo

    # 3. Idade / Faixa etária
    tem_idade = ctx_atual and (
        ctx_atual.filtros.idade_anos is not None
        or ctx_atual.filtros.idade_min is not None
        or ctx_atual.filtros.idade_max is not None
        or ctx_atual.filtros.faixa_etaria is not None
    )
    if tem_idade and ctx_atual is not None:
        idade_anos = ctx_atual.filtros.idade_anos
        idade_min = ctx_atual.filtros.idade_min
        idade_max = ctx_atual.filtros.idade_max
        faixa_etaria = ctx_atual.filtros.faixa_etaria
    else:
        idade_anos = contexto.filtros.idade_anos
        idade_min = contexto.filtros.idade_min
        idade_max = contexto.filtros.idade_max
        faixa_etaria = contexto.filtros.faixa_etaria

    # 4. Anos Epidemiológicos / Período
    limpar_anos = bool(
        re.search(
            r"\b(em\s+)?todos\s+os\s+anos\b|\b(em\s+)?qualquer\s+ano\b|\btodo\s+ano\b|\bserie\s+historica\b|\btodo\s+o\s+periodo\b",
            t_norm,
        )
    )
    if limpar_anos:
        anos_epi: list[int] = []
        periodo = None
    elif ctx_atual and ctx_atual.filtros.periodo is not None:
        anos_epi = []
        periodo = ctx_atual.filtros.periodo
    elif ctx_atual and ctx_atual.filtros.anos_epi:
        anos_epi = list(ctx_atual.filtros.anos_epi)
        periodo = None
    else:
        anos_epi = list(contexto.filtros.anos_epi)
        periodo = contexto.filtros.periodo

    # 5. Classificação Final (Etiologia)
    if ctx_atual and ctx_atual.filtros.classi_fin:
        classi_fin = list(ctx_atual.filtros.classi_fin)
    else:
        classi_fin = list(contexto.filtros.classi_fin)

    # 6. Gravidade
    if ctx_atual and ctx_atual.filtros.gravidade:
        gravidade = list(ctx_atual.filtros.gravidade)
    else:
        gravidade = list(contexto.filtros.gravidade)

    # 7. Métrica
    cls_sem = obter_classificador_semantico()
    intencao = cls_sem.classificar_intencao(texto)
    if intencao.metrica is not None:
        metrica = intencao.metrica
    elif re.search(r"\b(caso|casos|notificad[oa]s?)\b", t_norm):
        metrica = MetricaID.CASOS_NOTIFICADOS
    elif re.search(r"\b(obito|obitos|morte|mortes)\b", t_norm):
        metrica = MetricaID.OBITOS_TOTAIS
    elif re.search(r"\b(letalidade|mortalidade)\b", t_norm):
        metrica = MetricaID.LETALIDADE_ENCERRADOS
    elif re.search(r"\b(interna|internac|internad|hospital)\b", t_norm):
        metrica = MetricaID.HOSPITALIZACOES_TOTAIS
    elif re.search(r"\buti\b", t_norm):
        metrica = MetricaID.INTERNACOES_UTI
    else:
        metrica = contexto.metrica or MetricaID.CASOS_NOTIFICADOS

    # 8. Dimensões, ordenação e limite
    if ctx_atual and ctx_atual.dimensoes:
        dimensoes = list(ctx_atual.dimensoes)
        ordenacao = ctx_atual.ordenacao
        limite = ctx_atual.limite
    else:
        dimensoes = list(contexto.dimensoes)
        ordenacao = contexto.ordenacao
        limite = contexto.limite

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

    from epidemai.roteador import tem_intencao_conceitual_ou_documental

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


def extrair_contexto_ativo(historico: list[dict[str, str]] | None) -> ContextoAtivo | None:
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

        clausulas = dividir_oracoes(texto)
        for cl in clausulas:
            if not cl:
                continue

            from .roteador import tem_intencao_conceitual_ou_documental, _PADROES_DADOS

            cl_norm = _norm(cl)
            if tem_intencao_conceitual_ou_documental(cl) and not any(re.search(p, cl_norm) for p in _PADROES_DADOS):
                continue

            if contexto is None:
                consulta, sobras, _ = _resolver_com_cache(cl)
                if consulta is not None and not sobras and _eh_consulta_analitica(cl, consulta):
                    contexto = _contexto_de_spec(consulta)
                    break
            else:
                if detectar_elipse(cl):
                    consulta, sobras, _ = _aplicar_merge(cl, contexto)
                    if consulta is not None and not sobras:
                        contexto = _contexto_de_spec(consulta)
                        break
                else:
                    consulta, sobras, _ = _resolver_com_cache(cl)
                    if consulta is not None and not sobras:
                        if detectar_continuacao_analitica(cl, consulta, contexto):
                            consulta_herdada = _herdar_escopo(consulta, contexto)
                            contexto = _contexto_de_spec(consulta_herdada)
                            break
                        elif _eh_consulta_analitica(cl, consulta):
                            contexto = _contexto_de_spec(consulta)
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
    importa os dicionários canônicos de roteador via import lazy (dentro
    da função) para quebrar o ciclo de imports existente.

    A menção mais recente prevalece: uma troca explícita de agravo
    ("E na dengue?") atualiza o tópico, e uma volta a SRAG ("Voltando a SRAG")
    retorna ao domínio padrão. Se múltiplos agravos forem citados na mesma
    frase, o último mencionado no texto é o selecionado.
    """
    from .roteador import _OUTROS_AGRAVOS  # lazy: quebra o ciclo de imports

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
    """Resolve o turno atual considerando histórico, elipses e continuidade analítica."""
    contexto = extrair_contexto_ativo(historico)

    from .roteador import tem_intencao_conceitual_ou_documental, _PADROES_DADOS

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

    consulta_atual, sobras_atual, _ = _resolver_com_cache(pergunta_atual)

    if contexto is None:
        return ResultadoMescla(
            spec=consulta_atual,
            sobras=sobras_atual,
            eh_elipse=False,
            eh_continuacao=False,
        )

    if detectar_elipse(pergunta_atual):
        spec_m, sobras_m, _ = _aplicar_merge(pergunta_atual, contexto)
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
