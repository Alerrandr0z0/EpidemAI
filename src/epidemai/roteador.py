"""
ROTEADOR MULTIMODAL DE VIGILÂNCIA (FATIA 2, v0.1)
=================================================
Classifica as requisições recebidas no chat em 5 rotas epistêmicas:
- DADOS: Consulta quantitativa/analítica sobre a base de SRAG (Mossoró 2A ou Brasil 2B).
- DOCUMENTAL: Perguntas clínicas, conceituais, protocolos, guias e notas técnicas.
- HIBRIDO: Requer agregação de dados locais associados a condutas de manuais.
- CLARIFICAR: Pergunta ambígua, dados insuficientes para consulta determinística.
- FORA_DE_ESCOPO: Assuntos não relacionados à vigilância e saúde pública, ou
                 consultas sobre agravos/territórios não cobertos na 2A.

Invariantes implementados (P0-2)
--------------------------------
1. Perguntas conceituais/metodológicas ("O que é letalidade?", "Como é calculada...")
   são DOCUMENTAL, nunca DADOS.
2. Extrai explicitamente o agravo (SRAG vs dengue/chikungunya/oropouche).
3. Extrai explicitamente o território (Mossoró vs Brasil/Natal/outro estado/município).
4. Na subfatia 2A, consultas analíticas com agravo diferente de SRAG ou território
   diferente de Mossoró são barradas (FORA_DE_ESCOPO com motivo explícito),
   impedindo que números de Mossoró/SRAG sejam emitidos para outras localidades ou doenças.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
import unicodedata


def _normalizar_texto(s: str) -> str:
    """Remove diacríticos, acentos e pontuações para correspondência robusta."""
    nfd = unicodedata.normalize("NFD", s or "")
    sem_pont = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return " ".join(sem_pont.lower().split())


class RotaIntencao(str, Enum):
    DADOS = "DADOS"
    DOCUMENTAL = "DOCUMENTAL"
    HIBRIDO = "HIBRIDO"
    CLARIFICAR = "CLARIFICAR"
    FORA_DE_ESCOPO = "FORA_DE_ESCOPO"


@dataclass(frozen=True)
class EscopoDetectado:
    agravo: str | None
    territorio: str | None
    eh_srag: bool
    eh_mossoro: bool
    elegivel_2a: bool
    motivo_inelegibilidade: str | None = None


@dataclass(frozen=True)
class DecisaoRoteador:
    rota: RotaIntencao
    escopo: EscopoDetectado
    motivo: str
    confianca: float = 1.0


# ---------------------------------------------------------------------------
# Dicionários de termos
# ---------------------------------------------------------------------------
_TERMOS_FORA_GERAIS = {
    "previsao do tempo", "clima", "chover", "chuva", "temperatura",
    "futebol", "campeonato", "gol", "placar", "jogo",
    "receita", "bolo", "culinaria", "cozinhar",
    "trator", "depreciacao", "dolar", "cotacao", "bitcoin", "investimento",
    "poema", "filme", "musica", "cinema", "novela", "piada",
}

_OUTROS_AGRAVOS = {
    "dengue": "DENGUE",
    "chikungunya": "CHIKUNGUNYA",
    "zika": "ZIKA",
    "febre amarela": "FEBRE_AMARELA",
    "malaria": "MALARIA",
    "leishmaniose": "LEISHMANIOSE",
    "leptospirose": "LEPTOSPIROSE",
    "raiva": "RAIVA",
    "tuberculose": "TUBERCULOSE",
    "hanseniase": "HANSENIASE",
    "varicela": "VARICELA",
    "meningite": "MENINGITE",
    "mpox": "MPOX",
    "poliomielite": "POLIOMIELITE",
    "sarampo": "SARAMPO",
    "coqueluche": "COQUELUCHE",
    "difteria": "DIFTERIA",
    "rubeola": "RUBEOLA",
    "rubéola": "RUBEOLA",
    "tetano": "TETANO",
    "tétano": "TETANO",
    "caxumba": "CAXUMBA",
    "colera": "COLERA",
    "cólera": "COLERA",
    "botulismo": "BOTULISMO",
    "chagas": "CHAGAS",
    "rotavirose": "ROTAVIROSE",
    "hantavirose": "HANTAVIROSE",
    "febre maculosa": "FEBRE_MACULOSA",
    "esquistossomose": "ESQUISTOSSOMOSE",
}

_TERMOS_SRAG = {
    "srag", "sivep", "gripe", "influenza", "covid", "covid-19", "coronavirus",
    "vsr", "virus sincicial", "sindrome respiratoria", "respiratorio",
    "h1n1", "h3n2", "flurona", "sarscov2", "sars-cov-2", "sindrome gripal",
    "oseltamivir", "tamiflu", "gestante", "gestantes",
}

_OUTROS_TERRITORIOS = {
    "brasil": "BRASIL",
    "nacional": "BRASIL",
    "pais": "BRASIL",
    "natal": "NATAL",
    "fortaleza": "FORTALEZA",
    "recife": "RECIFE",
    "ceara": "CEARA",
    "paraiba": "PARAIBA",
    "rn": "RIO_GRANDE_DO_NORTE",
    "rio grande do norte": "RIO_GRANDE_DO_NORTE",
    "sao paulo": "SAO_PAULO",
    "rio de janeiro": "RIO_DE_JANEIRO",
}

_TERMOS_MOSSORO = {
    "mossoro", "mossoró", "municipio", "cidade", "local", "aqui"
} | {
    "alto do sumare", "santo antonio", "nova betania", "abolicoes", "centro",
    "santa delmira", "barrocas", "paredoes", "boa vista", "bom jardim",
    "aeroporto", "doze anos", "belo horizonte", "alto da conceicao",
}

# Expressões que indicam perguntas conceituais ou metodológicas sobre métricas
_PADROES_CONCEITUAIS = [
    r"\bo que e (a )?(taxa de )?letalidade\b",
    r"\bo que significa (a )?(taxa de )?letalidade\b",
    r"\bo que e (a )?(taxa de )?mortalidade\b",
    r"\bqual (e )?a diferenca entre letalidade e mortalidade\b",
    r"\bcomo (?:e|se) calcula(?:r|da|do)?( a)? (?:taxa de )?letalidade\b",
    r"\bcomo calcula(?:r|da|do)?( a)? (?:taxa de )?letalidade\b",
    r"\bqual (e )?a formula da letalidade\b",
    r"\bo que e srag\b",
    r"\bo que significa srag\b",
    r"\bqual a definicao de srag\b",
]

_PADROES_DOCUMENTAL = [
    r"\bo que diz\b",
    r"\bo que preconiza\b",
    r"\bo que orienta\b",
    r"\bqual ([eé] )?a definicao\b",
    r"\bqual ([eé] )?a conduta\b",
    r"\bqual o prazo\b",
    r"\bcomo deve ser feito\b",
    r"\bcomo coletar\b",
    r"\bquando ([eé] )?indicad[ao]\b",
    r"\bquais\s+(?:[eé]\s+)?(?:os\s+)?crit[eé]rios\b",
    r"\bcrit[eé]rios\s+(?:que\s+)?defin\w*\b",
    r"\bdefin(?:e|em|i[cç][aã]o)\s+de\s+notifica[cç][aã]o\b",
    r"\bcriterios clinicos\b",
    r"\bgrupos prioritarios\b",
    r"\bsinais de alerta\b",
    r"\bconduta\b",
    r"\bnota tecnica\b",
    r"\bguia de vigilancia\b",
    r"\bprotocolo\b",
    r"\bmanual\b",
    r"\bdiretri(?:z|zes|s)\b",
    r"\bmanejo clinico\b",
    r"\btratamento\b",
    r"\bfluxograma\b",
    r"\bisolamento\b",
    r"\bquarentena\b",
    r"\bpreven[cç][aã]o\b",
    r"\bprevenir\b",
    r"\bsintomas?\b",
    r"\bdiagn[oó]stico\b",
    r"\bvacina[cç][aã]o\b",
    r"\bvacinas?\b",
    r"\bminist[eé]rio da sa[uú]de\b",
]

_PADROES_DADOS = [
    r"\bquantos?\b",
    r"\bquantas?\b",
    r"\bqual o total\b",
    r"\btotal de\b",
    r"\bnumero de\b",
    r"\bmaior numero\b",
    r"\bmenor numero\b",
    r"\btaxa de letalidade\b",
    r"\bqual (foi|e|a) letalidade\b",
    r"\bletalidade de\b",
    r"\bletalidade em\b",
    r"\bletalidade por\b",
    r"\bletalidade entre\b",
    r"\bbairros?\b",
    r"\bdistribuicao\b",
    r"\bserie historica\b",
    r"\bpico de\b",
    r"\bproporcao\b",
    r"\bporcentagem\b",
    r"\bpercentual\b",
    r"\bhouve (algum|casos?|obitos?)\b",
    r"\bobitos por srag\b",
    r"\btaxa de ocupacao\b",
    r"\bcasos notificados\b",
    r"\bcasos confirmados\b",
    r"\b(morreram|morreu|faleceram|faleceu|perderam a vida|perdeu a vida|foram a obito|foi a obito)\b",
    r"\b(usaram respirador|usou respirador|foram intubad[oa]s?|foi intubad[oa]|entubad[oa]s?)\b",
    r"\b(foram para (?:a )?uti|foi para (?:a )?uti|ficaram na uti|ficou na uti)\b",
    r"\b(em\s+)?todos\s+os\s+casos\b",
    r"\b(nao\s+)?(?:tem|ha|existe|tiveram|teve|houve|existem)\s+(?:nenhum|algum|casos?|obitos?|mortes?)\b",
    r"\bnao\s+(?:tem\s+)?(?:nenhum|nenhuma|algum|alguma)\b",
    r"\b(?:nenhum|nenhuma|algum|alguma)\s+(?:homem|mulher|paciente|caso|obito|morte)\b",
    r"\bcasos\s+(?:de\s+homens|de\s+mulheres|em|no\s+bairro|na\s+zona)\b",
    r"\binternacoes em uti\b",
    r"\branking\b",
    r"\btop\s*\d+\b",
    r"\bagentes?\s+etiologic[oa]s?\b",
    r"\betiologia\b",
    r"\bclassificacao\s+final\b",
    r"\bprincipal\s+agente\b",
]


def tem_intencao_conceitual_ou_documental(pergunta: str) -> bool:
    """Verifica se a pergunta possui intenção clínica, normativa ou conceitual pura."""
    texto = _normalizar_texto(pergunta)
    return any(
        re.search(p, texto)
        for p in (_PADROES_CONCEITUAIS + _PADROES_DOCUMENTAL)
    )


def extrair_escopo(pergunta: str) -> EscopoDetectado:
    """Extrai entidades de agravo e território para blindagem da 2A."""
    texto = _normalizar_texto(pergunta)

    # 1. Agravo
    agravo_detectado = None
    for agravo_termo, agravo_canonico in _OUTROS_AGRAVOS.items():
        if re.search(r"\b" + re.escape(agravo_termo) + r"\b", texto):
            agravo_detectado = agravo_canonico
            break

    eh_srag = any(re.search(r"\b" + re.escape(t) + r"\b", texto) for t in _TERMOS_SRAG)
    if eh_srag and agravo_detectado is None:
        agravo_detectado = "SRAG"
    elif agravo_detectado is None:
        # Se não mencionou outro agravo e estiver no contexto de vigilância
        agravo_detectado = "SRAG"
        eh_srag = True

    # 2. Território
    territorio_detectado = None
    for terr_termo, terr_canonico in _OUTROS_TERRITORIOS.items():
        if re.search(r"\b" + re.escape(terr_termo) + r"\b", texto):
            territorio_detectado = terr_canonico
            break

    eh_mossoro = any(re.search(r"\b" + re.escape(t) + r"\b", texto) for t in _TERMOS_MOSSORO)
    if eh_mossoro and territorio_detectado is None:
        territorio_detectado = "MOSSORO"
    elif territorio_detectado is None:
        # Default de territorialidade do assistente local de Mossoró
        territorio_detectado = "MOSSORO"
        eh_mossoro = True

    # 3. Elegibilidade para subfatia 2A
    elegivel = (eh_srag and agravo_detectado == "SRAG") and (
        eh_mossoro and territorio_detectado == "MOSSORO"
    )
    motivo = None
    if not eh_srag or agravo_detectado != "SRAG":
        motivo = f"agravo_nao_atendido_na_2a ({agravo_detectado})"
    elif not eh_mossoro or territorio_detectado != "MOSSORO":
        motivo = f"territorio_nao_atendido_na_2a ({territorio_detectado})"

    return EscopoDetectado(
        agravo=agravo_detectado,
        territorio=territorio_detectado,
        eh_srag=eh_srag,
        eh_mossoro=eh_mossoro,
        elegivel_2a=elegivel,
        motivo_inelegibilidade=motivo,
    )


def classificar_intencao_rapida(pergunta: str, historico: list[dict[str, str]] | None = None) -> RotaIntencao:
    """Classificador rápido compatível com assinatura legada."""
    decisao = avaliar_requisicao(pergunta, historico=historico)
    return decisao.rota


def rotear(pergunta: str, historico: list[dict[str, str]] | None = None) -> RotaIntencao:
    """Classifica a pergunta em uma das rotas epistêmicas."""
    return classificar_intencao_rapida(pergunta, historico=historico)


def avaliar_requisicao(
    pergunta: str,
    historico: list[dict[str, str]] | None = None,
) -> DecisaoRoteador:
    """Avaliação rigorosa de rota, escopo e conformidade epistêmica."""
    texto = _normalizar_texto(pergunta)
    escopo = extrair_escopo(pergunta)

    # 1. Filtro fora de escopo geral (não é saúde)
    if any(termo in texto for termo in _TERMOS_FORA_GERAIS):
        termos_saude = _TERMOS_SRAG | set(_OUTROS_AGRAVOS.keys()) | {
            "obito", "obitos", "paciente", "uti", "leito", "hospital",
            "vacina", "vacinacao", "sintoma", "febre", "tosse"
        }
        if not any(t in texto for t in termos_saude):
            return DecisaoRoteador(
                rota=RotaIntencao.FORA_DE_ESCOPO,
                escopo=escopo,
                motivo="tema_fora_da_saude_publica",
            )

    # 2. Perguntas conceituais/metodológicas sobre indicadores (DOCUMENTAL puro)
    for padrao in _PADROES_CONCEITUAIS:
        if re.search(padrao, texto):
            return DecisaoRoteador(
                rota=RotaIntencao.DOCUMENTAL,
                escopo=escopo,
                motivo="pergunta_conceitual_ou_metodologica",
            )

    tem_dados = any(re.search(p, texto) for p in _PADROES_DADOS)
    tem_doc = any(re.search(p, texto) for p in _PADROES_DOCUMENTAL)

    # 3. Proteção OOS via tópico ativo: quando o tópico ativo da conversa
    # não é coberto pela base analítica local (SIVEP/SRAG), qualquer consulta
    # com intenção analítica sem citar agravo explicitamente é FORA_DE_ESCOPO.
    # Avaliado ANTES da continuidade analítica para não ressuscitar um QuerySpec
    # de SRAG antigo quando a conversa já mudou de agravo.
    if historico:
        from .estado_conversacional import extrair_topico_ativo

        topico = extrair_topico_ativo(historico)
        eh_topico_local = topico in {"SRAG", "COVID-19", "Influenza"}
        if not eh_topico_local:
            t_norm = _normalizar_texto(pergunta)
            agravo_explicito = (
                any(re.search(rf"\b{re.escape(k)}\b", t_norm) for k in _OUTROS_AGRAVOS)
                or any(re.search(rf"\b{re.escape(t)}\b", t_norm) for t in _TERMOS_SRAG)
            )
            if not agravo_explicito:
                intencao_analitica = tem_dados or (
                    any(termo in texto for termo in ["obitos", "casos", "uti", "internacoes", "letalidade"])
                    and bool(re.search(r"\b202\d\b", texto))
                )
                if not intencao_analitica:
                    from .estado_conversacional import detectar_elipse

                    intencao_analitica = detectar_elipse(pergunta)

                if intencao_analitica:
                    motivo_ineleg = f"agravo_nao_atendido_na_2a ({topico.upper()})"
                    escopo_recusa = EscopoDetectado(
                        agravo=topico.upper(),
                        territorio=escopo.territorio,
                        eh_srag=False,
                        eh_mossoro=escopo.eh_mossoro,
                        elegivel_2a=False,
                        motivo_inelegibilidade=motivo_ineleg,
                    )
                    return DecisaoRoteador(
                        rota=RotaIntencao.FORA_DE_ESCOPO,
                        escopo=escopo_recusa,
                        motivo=f"analitica_fora_de_escopo_topico_ativo_{topico.lower()}",
                    )

    # 4. Continuidade analítica (elipses ou continuidade contextual no histórico)
    if historico:
        from .estado_conversacional import resolver_turno_com_historico

        res = resolver_turno_com_historico(pergunta, historico)

        if res.eh_elipse and res.sobras:
            return DecisaoRoteador(
                rota=RotaIntencao.DADOS,
                escopo=escopo,
                motivo="elipse_dominio_nao_suportado",
            )

        if (res.eh_elipse or res.eh_continuacao) and res.spec is not None:
            if not escopo.elegivel_2a:
                return DecisaoRoteador(
                    rota=RotaIntencao.FORA_DE_ESCOPO,
                    escopo=escopo,
                    motivo=f"consulta_analitica_fora_do_escopo_2a: {escopo.motivo_inelegibilidade}",
                )
            return DecisaoRoteador(
                rota=RotaIntencao.DADOS,
                escopo=escopo,
                motivo=(
                    "elipse_continuidade_analitica"
                    if res.eh_elipse
                    else "continuacao_analitica_contextual"
                ),
            )

    # 5. Perguntas com intenção analítica/quantitativa
    if tem_dados:
        # Se for sobre agravo diferente de SRAG ou território fora de Mossoró:
        # não pode rotear para DADOS do snapshot local 2A
        if not escopo.elegivel_2a:
            if tem_doc:
                # Pergunta híbrida sobre outro agravo/território: cai no documental
                return DecisaoRoteador(
                    rota=RotaIntencao.DOCUMENTAL,
                    escopo=escopo,
                    motivo=f"analitico_fora_de_escopo_redirecionado_para_normativo: {escopo.motivo_inelegibilidade}",
                )
            return DecisaoRoteador(
                rota=RotaIntencao.FORA_DE_ESCOPO,
                escopo=escopo,
                motivo=f"consulta_analitica_fora_do_escopo_2a: {escopo.motivo_inelegibilidade}",
            )

        if tem_doc:
            return DecisaoRoteador(
                rota=RotaIntencao.HIBRIDO,
                escopo=escopo,
                motivo="combina_dados_locais_e_condutas_documentais",
            )
        return DecisaoRoteador(
            rota=RotaIntencao.DADOS,
            escopo=escopo,
            motivo="consulta_quantitativa_elegivel_2a",
        )

    # 4. Perguntas documentais puras
    if tem_doc:
        return DecisaoRoteador(
            rota=RotaIntencao.DOCUMENTAL,
            escopo=escopo,
            motivo="pergunta_clinica_normativa_ou_protocolar",
        )

    # 5. Consultas nominais de dados sem verbos de contagem (ex: "Óbitos por SRAG em 2021")
    if (
        escopo.elegivel_2a
        and any(termo in texto for termo in ["obitos", "casos", "uti", "internacoes", "letalidade"])
        and bool(re.search(r"\b202\d\b", texto))
    ):
        return DecisaoRoteador(
            rota=RotaIntencao.DADOS,
            escopo=escopo,
            motivo="consulta_nominal_quantitativa_com_ano",
        )

    # 6. Continuidade conversacional dependente do histórico (tópico ativo do diálogo)
    if historico:
        from .pipeline import _eh_pergunta_dependente
        from .estado_conversacional import extrair_topico_ativo

        if _eh_pergunta_dependente(pergunta, historico):
            topico = extrair_topico_ativo(historico)
            if topico in {"SRAG", "COVID-19", "Influenza"} or topico.lower() in _OUTROS_AGRAVOS or topico in _OUTROS_AGRAVOS:
                return DecisaoRoteador(
                    rota=RotaIntencao.DOCUMENTAL,
                    escopo=escopo,
                    motivo=f"continuidade_documental_topico_{topico.lower()}",
                )

    # 7. Fallback seguro para contexto em saúde: DOCUMENTAL
    termos_saude_geral = _TERMOS_SRAG | set(_OUTROS_AGRAVOS.keys()) | {
        "saude", "vigilancia", "epidemiologia", "vacina", "sintoma"
    }
    if any(termo in texto for termo in termos_saude_geral):
        return DecisaoRoteador(
            rota=RotaIntencao.DOCUMENTAL,
            escopo=escopo,
            motivo="fallback_contextual_saude",
        )

    return DecisaoRoteador(
        rota=RotaIntencao.FORA_DE_ESCOPO,
        escopo=escopo,
        motivo="sem_termos_de_saude_ou_vigilancia",
    )
