"""Módulo de rastreamento de estado conversacional e herança de filtros (epidemai.estado_conversacional).

Permite a continuidade de diálogos analíticos epidemiológicos através da
identificação de elipses conversacionais e mescla determinística de filtros.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import re

from epidemai.analitico import _norm, obter_classificador_semantico, resolver_consulta_analitica
from epidemai.consulta import Consulta, DimensaoID, Escopo, Filtros, MetricaID, Ordenacao, Periodo

# Cache LRU do resolver por texto: o replay do histórico reavalia cada turno a cada
# requisição e compilar a consulta é determinístico, então o resultado é
# reutilizado. O cache devolve SEMPRE uma cópia profunda — os objetos em cache
# nunca são expostos a mutação externa.
_CACHE_RESOLVER: OrderedDict[str, tuple[Consulta | None, list[str], str | None]] = OrderedDict()
_CACHE_LIMITE = 256


def _resolver_com_cache(texto: str) -> tuple[Consulta | None, list[str], str | None]:
    if texto in _CACHE_RESOLVER:
        _CACHE_RESOLVER.move_to_end(texto)
        consulta, sobras, erro = _CACHE_RESOLVER[texto]
    else:
        consulta, sobras, erro = resolver_consulta_analitica(texto)
        if len(_CACHE_RESOLVER) >= _CACHE_LIMITE:
            _CACHE_RESOLVER.popitem(last=False)
        _CACHE_RESOLVER[texto] = (consulta, sobras, erro)
    return (
        consulta.model_copy(deep=True) if consulta is not None else None,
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


def _eh_consulta_analitica(texto: str, consulta: Consulta | None) -> bool:
    """Verifica se uma consulta contém conteúdo analítico relevante para fixar contexto."""
    if consulta is None:
        return False
    filtros = consulta.filtros
    tem_filtros = bool(
        filtros.bairros
        or filtros.sexo
        or filtros.anos_epi
        or filtros.idade_anos is not None
        or filtros.idade_min is not None
        or filtros.idade_max is not None
        or filtros.faixa_etaria
        or filtros.gravidade
        or filtros.classi_fin
        or filtros.periodo is not None
        or consulta.dimensoes
    )
    if tem_filtros:
        return True

    t_norm = _norm(texto)
    termos_analiticos = (
        "caso", "casos", "obito", "obitos", "morte", "mortes", "letalidade",
        "interna", "hospital", "uti", "ventilacao", "respirador", "srag",
        "covid", "influenza", "gripe", "notificad", "notificacao", "notificacoes",
        "quantos", "quantas", "taxa", "incidencia", "pico"
    )
    return any(re.search(r"\b" + re.escape(termo), t_norm) for termo in termos_analiticos)


def _aplicar_merge(
    texto: str,
    contexto: ContextoAtivo,
) -> tuple[Consulta | None, list[str], str | None]:
    """Mescla deterministicamente a consulta do texto atual com o contexto ativo."""
    consulta_atual, dominios_proibidos, erro = _resolver_com_cache(texto)
    if dominios_proibidos:
        return None, dominios_proibidos, erro

    t_norm = _norm(texto)

    # 1. Bairros
    if consulta_atual and consulta_atual.filtros.bairros:
        bairros = list(consulta_atual.filtros.bairros)
    else:
        bairros = list(contexto.filtros.bairros)

    # 2. Sexo
    if consulta_atual and consulta_atual.filtros.sexo is not None:
        sexo = consulta_atual.filtros.sexo
    else:
        sexo = contexto.filtros.sexo

    # 3. Idade / Faixa etária
    tem_idade = consulta_atual and (
        consulta_atual.filtros.idade_anos is not None
        or consulta_atual.filtros.idade_min is not None
        or consulta_atual.filtros.idade_max is not None
        or consulta_atual.filtros.faixa_etaria is not None
    )
    if tem_idade:
        idade_anos = consulta_atual.filtros.idade_anos
        idade_min = consulta_atual.filtros.idade_min
        idade_max = consulta_atual.filtros.idade_max
        faixa_etaria = consulta_atual.filtros.faixa_etaria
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
    elif consulta_atual and consulta_atual.filtros.periodo is not None:
        anos_epi = []
        periodo = consulta_atual.filtros.periodo
    elif consulta_atual and consulta_atual.filtros.anos_epi:
        anos_epi = list(consulta_atual.filtros.anos_epi)
        periodo = None
    else:
        anos_epi = list(contexto.filtros.anos_epi)
        periodo = contexto.filtros.periodo

    # 5. Classificação Final (Etiologia)
    if consulta_atual and consulta_atual.filtros.classi_fin:
        classi_fin = list(consulta_atual.filtros.classi_fin)
    else:
        classi_fin = list(contexto.filtros.classi_fin)

    # 6. Gravidade
    if consulta_atual and consulta_atual.filtros.gravidade:
        gravidade = list(consulta_atual.filtros.gravidade)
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
    if consulta_atual and consulta_atual.dimensoes:
        dimensoes = list(consulta_atual.dimensoes)
        ordenacao = consulta_atual.ordenacao
        limite = consulta_atual.limite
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

    consulta = Consulta(
        escopo=Escopo(agravo="SRAG", territorio="Mossoró", fonte="2A"),
        metrica=metrica,
        dimensoes=dimensoes,
        filtros=filtros,
        ordenacao=ordenacao,
        limite=limite,
    )
    return consulta, [], None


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

        if contexto is None:
            consulta, _, _ = _resolver_com_cache(texto)
            if consulta is not None and _eh_consulta_analitica(texto, consulta):
                contexto = ContextoAtivo(
                    filtros=consulta.filtros.model_copy(deep=True),
                    metrica=consulta.metrica,
                    dimensoes=list(consulta.dimensoes),
                    ordenacao=consulta.ordenacao,
                    limite=consulta.limite,
                )
        else:
            if detectar_elipse(texto):
                consulta, _, _ = _aplicar_merge(texto, contexto)
                if consulta is not None:
                    contexto = ContextoAtivo(
                        filtros=consulta.filtros.model_copy(deep=True),
                        metrica=consulta.metrica,
                        dimensoes=list(consulta.dimensoes),
                        ordenacao=consulta.ordenacao,
                        limite=consulta.limite,
                    )
            else:
                consulta, _, _ = _resolver_com_cache(texto)
                if consulta is not None and _eh_consulta_analitica(texto, consulta):
                    contexto = ContextoAtivo(
                        filtros=consulta.filtros.model_copy(deep=True),
                        metrica=consulta.metrica,
                        dimensoes=list(consulta.dimensoes),
                        ordenacao=consulta.ordenacao,
                        limite=consulta.limite,
                    )

    return contexto


def mesclar_filtros_com_historico(
    pergunta_atual: str,
    historico: list[dict[str, str]] | None,
) -> tuple[Consulta | None, list[str], bool]:
    """Mescla a pergunta atual com os filtros ativos extraídos do histórico.

    Retorna:
        tuple[Consulta | None, list[str], bool]:
            - consulta: objeto Consulta compilado/mesclado ou None se inválido
            - dominios_nao_suportados: lista de domínios rejeitados (ex: vacina)
            - eh_elipse: booleano indicando se a pergunta foi tratada como elipse conversacional
    """
    contexto = extrair_contexto_ativo(historico)
    eh_elipse = detectar_elipse(pergunta_atual) if contexto is not None else False

    if not eh_elipse or contexto is None:
        consulta, sobras, _ = _resolver_com_cache(pergunta_atual)
        return consulta, sobras, False

    consulta_mesclada, sobras, _ = _aplicar_merge(pergunta_atual, contexto)
    return consulta_mesclada, sobras, True
