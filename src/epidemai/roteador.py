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

from .padroes_consulta import (
    _OUTROS_AGRAVOS as _OUTROS_AGRAVOS,
    _PADROES_CONCEITUAIS as _PADROES_CONCEITUAIS,
    _PADROES_DADOS as _PADROES_DADOS,
    _PADROES_DOCUMENTAL as _PADROES_DOCUMENTAL,
    _TERMOS_SRAG as _TERMOS_SRAG,
    _eh_pergunta_dependente as _eh_pergunta_dependente,
    _normalizar_texto as _normalizar_texto,
    tem_intencao_conceitual_ou_documental as tem_intencao_conceitual_ou_documental,
)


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


def _decidir_oos_topico_ativo(
    pergunta: str,
    texto: str,
    historico: list[dict[str, str]],
    escopo: EscopoDetectado,
    *,
    tem_dados: bool,
) -> DecisaoRoteador | None:
    from .estado_conversacional import detectar_elipse, extrair_topico_ativo

    topico = extrair_topico_ativo(historico)
    if topico in {"SRAG", "COVID-19", "Influenza"}:
        return None
    t_norm = _normalizar_texto(pergunta)
    agravo_explicito = (
        any(re.search(rf"\b{re.escape(k)}\b", t_norm) for k in _OUTROS_AGRAVOS)
        or any(re.search(rf"\b{re.escape(t)}\b", t_norm) for t in _TERMOS_SRAG)
    )
    if agravo_explicito:
        return None
    intencao_analitica = tem_dados or (
        any(termo in texto for termo in ["obitos", "casos", "uti", "internacoes", "letalidade"])
        and bool(re.search(r"\b202\d\b", texto))
    ) or detectar_elipse(pergunta)
    if not intencao_analitica:
        return None
    escopo_recusa = EscopoDetectado(
        agravo=topico.upper(),
        territorio=escopo.territorio,
        eh_srag=False,
        eh_mossoro=escopo.eh_mossoro,
        elegivel_2a=False,
        motivo_inelegibilidade=f"agravo_nao_atendido_na_2a ({topico.upper()})",
    )
    return DecisaoRoteador(
        rota=RotaIntencao.FORA_DE_ESCOPO,
        escopo=escopo_recusa,
        motivo=f"analitica_fora_de_escopo_topico_ativo_{topico.lower()}",
    )


def _decidir_continuidade_analitica(
    pergunta: str,
    historico: list[dict[str, str]],
    escopo: EscopoDetectado,
    _analise=None,
) -> DecisaoRoteador | None:
    from .estado_conversacional import resolver_turno_com_historico

    res = (_analise.mesclar(pergunta, historico) if _analise is not None
           else resolver_turno_com_historico(pergunta, historico))
    if res.eh_elipse and not escopo.elegivel_2a:
        return DecisaoRoteador(
            rota=RotaIntencao.FORA_DE_ESCOPO, escopo=escopo,
            motivo=f"consulta_analitica_fora_do_escopo_2a: {escopo.motivo_inelegibilidade}",
        )
    if res.eh_elipse and res.sobras:
        return DecisaoRoteador(rota=RotaIntencao.DADOS, escopo=escopo, motivo="elipse_dominio_nao_suportado")
    if not ((res.eh_elipse or res.eh_continuacao) and res.spec is not None):
        return None
    if not escopo.elegivel_2a:
        return DecisaoRoteador(
            rota=RotaIntencao.FORA_DE_ESCOPO,
            escopo=escopo,
            motivo=f"consulta_analitica_fora_do_escopo_2a: {escopo.motivo_inelegibilidade}",
        )
    return DecisaoRoteador(
        rota=RotaIntencao.DADOS,
        escopo=escopo,
        motivo="elipse_continuidade_analitica" if res.eh_elipse else "continuacao_analitica_contextual",
    )


def _decidir_intencao_explicita(escopo: EscopoDetectado, *, tem_dados: bool, tem_doc: bool) -> DecisaoRoteador | None:
    if tem_dados:
        if not escopo.elegivel_2a:
            if tem_doc:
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
                rota=RotaIntencao.HIBRIDO, escopo=escopo, motivo="combina_dados_locais_e_condutas_documentais"
            )
        return DecisaoRoteador(rota=RotaIntencao.DADOS, escopo=escopo, motivo="consulta_quantitativa_elegivel_2a")
    if tem_doc:
        return DecisaoRoteador(
            rota=RotaIntencao.DOCUMENTAL, escopo=escopo, motivo="pergunta_clinica_normativa_ou_protocolar"
        )
    return None


def _decidir_continuidade_documental_ou_fallback(
    pergunta: str,
    texto: str,
    historico: list[dict[str, str]] | None,
    escopo: EscopoDetectado,
) -> DecisaoRoteador:
    if (
        escopo.elegivel_2a
        and any(termo in texto for termo in ["obitos", "casos", "uti", "internacoes", "letalidade"])
        and bool(re.search(r"\b202\d\b", texto))
    ):
        return DecisaoRoteador(rota=RotaIntencao.DADOS, escopo=escopo, motivo="consulta_nominal_quantitativa_com_ano")
    if historico:
        from .estado_conversacional import extrair_topico_ativo

        if _eh_pergunta_dependente(pergunta, historico):
            topico = extrair_topico_ativo(historico)
            if topico in {"SRAG", "COVID-19", "Influenza"} or topico.lower() in _OUTROS_AGRAVOS or topico in _OUTROS_AGRAVOS:
                return DecisaoRoteador(
                    rota=RotaIntencao.DOCUMENTAL, escopo=escopo, motivo=f"continuidade_documental_topico_{topico.lower()}"
                )
    termos_saude_geral = _TERMOS_SRAG | set(_OUTROS_AGRAVOS.keys()) | {
        "saude", "vigilancia", "epidemiologia", "vacina", "sintoma"
    }
    if any(termo in texto for termo in termos_saude_geral):
        return DecisaoRoteador(rota=RotaIntencao.DOCUMENTAL, escopo=escopo, motivo="fallback_contextual_saude")
    return DecisaoRoteador(rota=RotaIntencao.FORA_DE_ESCOPO, escopo=escopo, motivo="sem_termos_de_saude_ou_vigilancia")


def avaliar_requisicao(
    pergunta: str,
    historico: list[dict[str, str]] | None = None,
) -> DecisaoRoteador:
    return _avaliar_requisicao(pergunta, historico)


def _avaliar_requisicao(pergunta, historico=None, _analise=None):
    """Avaliação rigorosa de rota, escopo e conformidade epistêmica."""
    texto = _normalizar_texto(pergunta)
    escopo = extrair_escopo(pergunta)

    if any(termo in texto for termo in _TERMOS_FORA_GERAIS):
        termos_saude = _TERMOS_SRAG | set(_OUTROS_AGRAVOS.keys()) | {
            "obito", "obitos", "paciente", "uti", "leito", "hospital",
            "vacina", "vacinacao", "sintoma", "febre", "tosse",
        }
        if not any(t in texto for t in termos_saude):
            return DecisaoRoteador(rota=RotaIntencao.FORA_DE_ESCOPO, escopo=escopo, motivo="tema_fora_da_saude_publica")

    if any(re.search(padrao, texto) for padrao in _PADROES_CONCEITUAIS):
        return DecisaoRoteador(rota=RotaIntencao.DOCUMENTAL, escopo=escopo, motivo="pergunta_conceitual_ou_metodologica")

    tem_dados = any(re.search(p, texto) for p in _PADROES_DADOS)
    tem_doc = any(re.search(p, texto) for p in _PADROES_DOCUMENTAL)

    # Proteção OOS avaliada ANTES da continuidade analítica para não ressuscitar QuerySpec de SRAG
    # quando a conversa já mudou de agravo.
    if historico:
        decisao = _decidir_oos_topico_ativo(pergunta, texto, historico, escopo, tem_dados=tem_dados)
        if decisao is not None:
            return decisao
        decisao = (_decidir_continuidade_analitica(pergunta, historico, escopo, _analise)
                   if _analise is not None else _decidir_continuidade_analitica(pergunta, historico, escopo))
        if decisao is not None:
            return decisao

    decisao = _decidir_intencao_explicita(escopo, tem_dados=tem_dados, tem_doc=tem_doc)
    if decisao is not None:
        return decisao
    return _decidir_continuidade_documental_ou_fallback(pergunta, texto, historico, escopo)
