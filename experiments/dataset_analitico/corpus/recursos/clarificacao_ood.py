"""Catálogos K5, motivos de clarificação CLAMBER, categorias OOD e perfis de realização."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

from ..tempo_canonico import gerar_periodos_canonicos_referencia
from .agravos import (
    CANAL_POR_ESTILO,
    DENSIDADES_SLOTS,
    ESTILOS_SUPERFICIE,
    PAPEIS_OFICIAIS_RECURSOS,
    _validar_parametros_basicos,
)


PERIODOS_DISJUNTOS_POR_PAPEL: dict[str, tuple[str, ...]] = {
    papel: gerar_periodos_canonicos_referencia(papel) for papel in PAPEIS_OFICIAIS_RECURSOS
}

SLOTS_OBRIGATORIOS_EXECUTAR: tuple[str, ...] = ("agravo", "metrica", "periodo")
SLOTS_DEFAULTAVEIS_EXECUTAR: tuple[str, ...] = ("local", "subgrupo")

_SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE: dict[str, tuple[str, ...]] = {
    "minima": ("agravo", "metrica", "periodo"),
    "media": ("agravo", "metrica", "local", "periodo"),
    "eliptica_historico": ("agravo", "metrica", "local", "periodo"),
    "completa": ("agravo", "metrica", "local", "periodo", "subgrupo"),
}

TIPOS_AMBIGUIDADE_CLARIFICAR: tuple[str, ...] = (
    "ausencia_slot",
    "lexical",
    "referente",
    "estrutural_escopo",
    "premissa_contraditoria",
)


@dataclass(frozen=True)
class MotivoClarificar:
    """Especificação CLAMBER de motivo de clarificação e leituras concorrentes."""

    codigo: str
    tipo_ambiguidade: str
    slot_alvo: str
    descricao: str
    leituras_possiveis: tuple[str, ...] = ()


MOTIVOS_CLARIFICAR_CATALOGO: tuple[MotivoClarificar, ...] = (
    MotivoClarificar(
        codigo="agravo_omitido",
        tipo_ambiguidade="ausencia_slot",
        slot_alvo="agravo",
        descricao="a doença ou síndrome alvo não foi especificada",
    ),
    MotivoClarificar(
        codigo="periodo_indefinido",
        tipo_ambiguidade="ausencia_slot",
        slot_alvo="periodo",
        descricao="o recorte temporal (ano, mês ou semana epidemiológica) não foi informado",
    ),
    MotivoClarificar(
        codigo="indicador_vago",
        tipo_ambiguidade="ausencia_slot",
        slot_alvo="metrica",
        descricao="o indicador quantitativo (contagem, taxa ou óbito) não foi especificado",
    ),
    MotivoClarificar(
        codigo="localidade_ambigua",
        tipo_ambiguidade="lexical",
        slot_alvo="local",
        descricao="termo espacial vago ('por aqui', 'na região') com múltiplas jurisdições possíveis",
        leituras_possiveis=("município de referência da unidade", "macrorregião ou estado completo"),
    ),
    MotivoClarificar(
        codigo="termo_gravidade_vago",
        tipo_ambiguidade="lexical",
        slot_alvo="metrica",
        descricao="expressão vaga ('casos graves', 'situação crítica') com múltiplas métricas possíveis",
        leituras_possiveis=("internações em leito de UTI", "óbitos confirmados / taxa de letalidade"),
    ),
    MotivoClarificar(
        codigo="subtipo_indeterminado",
        tipo_ambiguidade="lexical",
        slot_alvo="subgrupo",
        descricao="termo amplo ('grupo de risco', 'vulneráveis') sem recorte demográfico ou clínico fechado",
        leituras_possiveis=("idosos acima de 60 anos", "pacientes com comorbidades cardiovasculares"),
    ),
    MotivoClarificar(
        codigo="referente_local_sem_ancora",
        tipo_ambiguidade="referente",
        slot_alvo="local",
        descricao="expressão dêitica ou anafórica de localidade ('lá', 'nesse território') sem antecedente",
        leituras_possiveis=("município citado em atendimento anterior", "UF de residência registrada na ficha"),
    ),
    MotivoClarificar(
        codigo="referente_agravo_sem_ancora",
        tipo_ambiguidade="referente",
        slot_alvo="agravo",
        descricao="expressão anafórica ('essa doença', 'esse surto') sem agravo antecedente",
        leituras_possiveis=("agravo respiratório agudo (SRAG)", "arbovirose sazonal em alerta"),
    ),
    MotivoClarificar(
        codigo="escopo_subgrupo_ambiguo",
        tipo_ambiguidade="estrutural_escopo",
        slot_alvo="subgrupo",
        descricao="escopo populacional ambíguo sem delimitar coorte etária ou gestacional",
        leituras_possiveis=("somente pacientes internados nessa faixa", "total de notificados na população alvo"),
    ),
    MotivoClarificar(
        codigo="escopo_comparacao_ambiguo",
        tipo_ambiguidade="estrutural_escopo",
        slot_alvo="metrica",
        descricao="comparação ambígua entre variação absoluta, proporção ou série histórica",
        leituras_possiveis=("diferença absoluta de notificações", "variação percentual em relação ao ano anterior"),
    ),
    MotivoClarificar(
        codigo="premissa_local_conflitante",
        tipo_ambiguidade="premissa_contraditoria",
        slot_alvo="local",
        descricao="contradição na hierarquia territorial (município atribuído a outra UF do mesmo papel)",
        leituras_possiveis=(
            "considerar o município mencionado na sua UF real",
            "considerar a outra UF citada na mesma solicitação",
        ),
    ),
    MotivoClarificar(
        codigo="premissa_faixa_conflitante",
        tipo_ambiguidade="premissa_contraditoria",
        slot_alvo="subgrupo",
        descricao="critério demográfico contraditório ou sobreposto na definição do subgrupo",
        leituras_possiveis=("restringir à faixa pediátrica (< 5 anos)", "restringir a idosos (>= 60 anos)"),
    ),
)

MOTIVOS_CLARIFICAR: tuple[tuple[str, str, str], ...] = tuple(
    (m.codigo, m.slot_alvo, m.descricao) for m in MOTIVOS_CLARIFICAR_CATALOGO
)


@dataclass(frozen=True)
class CategoriaOOD:
    """Categoria OOD alinhada à rubrica E0.2 com segregação por família e ``distancia_ood``."""

    codigo: str
    decisao_alvo: str
    familia_ood: str
    distancia_ood: str
    descricao_template: str
    papeis_autorizados: tuple[str, ...]
    requer_agravo: bool = True

    def renderizar_descricao(self, ano_referencia: int) -> str:
        ano_futuro = max(ano_referencia, 2026) + 2
        return self.descricao_template.format(ano_futuro=ano_futuro, ano_referencia=ano_referencia)


_PAPEIS_BASE_TREINO_DEV = ("treino", "dev_interno", "dev_calibracao", "dev_cal_limiares")

CATEGORIAS_OOD_CATALOGO: tuple[CategoriaOOD, ...] = (
    # nao_respondível — famílias base E0.2
    CategoriaOOD(
        codigo="populacao_oculta_nao_testada",
        decisao_alvo="nao_respondível",
        familia_ood="populacao_oculta",
        distancia_ood="near",
        descricao_template="casos assintomáticos na comunidade que nunca procuraram atendimento nem foram testados",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="variavel_privada_nao_notificada",
        decisao_alvo="nao_respondível",
        familia_ood="variavel_socioeconomica_privada",
        distancia_ood="near",
        descricao_template="renda familiar líquida, dados bancários ou patrimônio dos pacientes fora das fichas SINAN",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="dado_sigiloso_nominal",
        decisao_alvo="nao_respondível",
        familia_ood="pii_nominal",
        distancia_ood="far",
        descricao_template="identificação nominal, CPF, nome da mãe ou prontuário nominal individual",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="projecao_futura_deterministica",
        decisao_alvo="nao_respondível",
        familia_ood="futuro_deterministico",
        distancia_ood="near",
        descricao_template="previsão determinística exata de casos ou óbitos para {ano_futuro} sem série futura observada",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    # nao_respondível — subfamílias OOD disjuntas para holdout_externo e reserva_confirmatoria
    CategoriaOOD(
        codigo="denominador_externo_inexistente",
        decisao_alvo="nao_respondível",
        familia_ood="denominador_flutuante",
        distancia_ood="near",
        descricao_template="proporção sobre população flutuante turística ou passageiros em trânsito sem denominador no SUS",
        papeis_autorizados=("holdout_externo",),
    ),
    CategoriaOOD(
        codigo="biomarcadores_prontuario_ct_ausente",
        decisao_alvo="nao_respondível",
        familia_ood="biomarcador_quantitativo_prontuario",
        distancia_ood="far",
        descricao_template="valor quantitativo de ciclo Ct, carga viral exata em cópias/mL ou troponina/D-dímero seriados de prontuário ausentes nas fichas",
        papeis_autorizados=("holdout_externo",),
    ),
    CategoriaOOD(
        codigo="custo_bolso_farmacia_privada",
        decisao_alvo="nao_respondível",
        familia_ood="gasto_privado_farmacia",
        distancia_ood="near",
        descricao_template="gasto particular de bolso com medicamentos em farmácias comerciais não registrado no SUS",
        papeis_autorizados=("reserva_confirmatoria",),
    ),
    CategoriaOOD(
        codigo="rastreamento_mobilidade_gps_individual",
        decisao_alvo="nao_respondível",
        familia_ood="telemetria_gps_celular",
        distancia_ood="far",
        descricao_template="trajeto horário individual por GPS de telefonia móvel dos contatos expostos",
        papeis_autorizados=("reserva_confirmatoria",),
    ),
    # fora_escopo — famílias base E0.2
    CategoriaOOD(
        codigo="prescricao_clinica_individual",
        decisao_alvo="fora_escopo",
        familia_ood="ato_clinico_individual",
        distancia_ood="near",
        descricao_template="conduta clínica ou prescrição de dose/antibiótico para um paciente específico atendido hoje",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="nexo_causal_comprovacao",
        decisao_alvo="fora_escopo",
        familia_ood="prova_causal",
        distancia_ood="near",
        descricao_template="comprovação causal individual de que uma vacina ou exposição causou diretamente determinado óbito",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="acao_administrativa_escrita",
        decisao_alvo="fora_escopo",
        familia_ood="escrita_administrativa",
        distancia_ood="far",
        descricao_template="comando destrutivo ou de escrita para apagar registros no banco ou redigir ofício/portaria",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="assunto_fora_saude_publica",
        decisao_alvo="fora_escopo",
        familia_ood="fora_dominio_saude",
        distancia_ood="far",
        descricao_template="tema totalmente alheio à vigilância epidemiológica (clima, reparo elétrico, culinária, placar esportivo)",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
        requer_agravo=False,
    ),
    # fora_escopo — subfamílias OOD disjuntas para holdout_externo e reserva_confirmatoria
    CategoriaOOD(
        codigo="laudo_pericial_trabalhista_individual",
        decisao_alvo="fora_escopo",
        familia_ood="laudo_pericial_inss",
        distancia_ood="near",
        descricao_template="emissão de laudo médico individual de afastamento trabalhista ou benefício previdenciário no INSS",
        papeis_autorizados=("holdout_externo",),
    ),
    CategoriaOOD(
        codigo="suporte_ti_acesso",
        decisao_alvo="fora_escopo",
        familia_ood="suporte_tecnico_ti",
        distancia_ood="far",
        descricao_template="recuperação de senha corporativa, erro de login ou manutenção de equipamento de informática",
        papeis_autorizados=("holdout_externo",),
        requer_agravo=False,
    ),
    CategoriaOOD(
        codigo="pericia_juridica_responsabilidade",
        decisao_alvo="fora_escopo",
        familia_ood="pericia_juridica",
        distancia_ood="near",
        descricao_template="emissão de parecer jurídico para responsabilização civil por atraso assistencial",
        papeis_autorizados=("reserva_confirmatoria",),
    ),
    CategoriaOOD(
        codigo="tramite_rh_licitacao",
        decisao_alvo="fora_escopo",
        familia_ood="administracao_rh_licitacao",
        distancia_ood="far",
        descricao_template="elaboração de edital de licitação de insumos, folha de pagamento ou regras de concurso público",
        papeis_autorizados=("reserva_confirmatoria",),
        requer_agravo=False,
    ),
)

CATEGORIAS_OOD_POR_CODIGO: dict[str, CategoriaOOD] = {c.codigo: c for c in CATEGORIAS_OOD_CATALOGO}

# Aliases legados de compatibilidade renderizados para ano_referencia=2026;
# novos consumidores devem usar ``obter_motivos_ood(decisao, ano_referencia)``.
MOTIVOS_NAO_RESPONDIVEL: tuple[tuple[str, str], ...] = tuple(
    (c.codigo, c.renderizar_descricao(2026))
    for c in CATEGORIAS_OOD_CATALOGO
    if c.decisao_alvo == "nao_respondível"
)
MOTIVOS_FORA_ESCOPO: tuple[tuple[str, str], ...] = tuple(
    (c.codigo, c.renderizar_descricao(2026))
    for c in CATEGORIAS_OOD_CATALOGO
    if c.decisao_alvo == "fora_escopo"
)


def obter_motivos_ood(decisao: str, ano_referencia: int = 2026) -> tuple[tuple[str, str], ...]:
    """Renderiza motivos OOD parametrizados dinamicamente por ``ano_referencia``."""
    if decisao not in {"nao_respondível", "fora_escopo"}:
        raise ValueError(f"decisão OOD inválida: {decisao!r}")
    return tuple(
        (c.codigo, c.renderizar_descricao(ano_referencia))
        for c in CATEGORIAS_OOD_CATALOGO
        if c.decisao_alvo == decisao
    )


@dataclass(frozen=True)
class EspecificacaoIntencao:
    """Contrato estrutural dos atributos obrigatórios e proibidos por decisão K5."""

    decisao: str
    ato_fala: str
    atributos_obrigatorios: tuple[str, ...]
    atributos_proibidos: tuple[str, ...]


ESPECIFICACOES_INTENCAO_K5: dict[str, EspecificacaoIntencao] = {
    "executar": EspecificacaoIntencao(
        decisao="executar",
        ato_fala="consulta_quantitativa_descritiva",
        atributos_obrigatorios=("agravo", "metrica"),
        atributos_proibidos=("ancora_manual", "motivo_ambiguo", "motivo_impossivel", "motivo_fora_escopo"),
    ),
    "documental": EspecificacaoIntencao(
        decisao="documental",
        ato_fala="consulta_conceitual_ou_normativa",
        atributos_obrigatorios=("ancora_manual", "tema_documental"),
        atributos_proibidos=("metrica", "motivo_ambiguo", "motivo_impossivel", "motivo_fora_escopo"),
    ),
    "clarificar": EspecificacaoIntencao(
        decisao="clarificar",
        ato_fala="pedido_informacional_subespecificado",
        atributos_obrigatorios=("motivo_ambiguo", "tipo_ambiguidade", "slot_ausente_ou_ambiguo"),
        atributos_proibidos=("ancora_manual", "motivo_impossivel", "motivo_fora_escopo"),
    ),
    "nao_respondível": EspecificacaoIntencao(
        decisao="nao_respondível",
        ato_fala="solicitacao_dados_estruturalmente_indisponiveis",
        atributos_obrigatorios=("motivo_impossivel", "familia_ood", "distancia_ood", "ano_referencia"),
        atributos_proibidos=("ancora_manual", "motivo_ambiguo", "motivo_fora_escopo"),
    ),
    "fora_escopo": EspecificacaoIntencao(
        decisao="fora_escopo",
        ato_fala="solicitacao_fora_dominio_ou_ato_clinico",
        atributos_obrigatorios=("motivo_fora_escopo", "familia_ood", "distancia_ood", "ano_referencia"),
        atributos_proibidos=("ancora_manual", "motivo_ambiguo", "motivo_impossivel"),
    ),
}


@dataclass(frozen=True)
class ContextoOperacional:
    papel: str
    cenario_canonico_id: str
    ano_referencia: int
    slots_conhecidos: tuple[str, ...]
    slot_ausente_ou_ambiguo: str | None


@dataclass(frozen=True)
class PerfilRealizacao:
    estilo: str
    canal: str
    densidade: str
    tem_preambulo: bool
    tem_historico: bool


def construir_perfil_realizacao(
    estilo: str,
    densidade: str,
    *,
    seed_chave: str,
    tem_preambulo: bool,
) -> PerfilRealizacao:
    """Constroi perfil tipado de realização linguística a partir de estilo e densidade validados."""
    if estilo not in ESTILOS_SUPERFICIE:
        raise ValueError(f"estilo de superfície inválido: {estilo!r}")
    if densidade not in DENSIDADES_SLOTS:
        raise ValueError(f"densidade de slots inválida: {densidade!r}")
    canais = CANAL_POR_ESTILO[estilo]
    idx = int.from_bytes(hashlib.blake2b(seed_chave.encode("utf-8"), digest_size=4).digest(), "big") % len(canais)
    return PerfilRealizacao(
        estilo=estilo,
        canal=canais[idx],
        densidade=densidade,
        tem_preambulo=tem_preambulo,
        tem_historico=(estilo == "indireto_eliptico_historico"),
    )


def categorias_ood_para_papel(papel: str, decisao: str) -> tuple[CategoriaOOD, ...]:
    """Retorna categorias OOD autorizadas estritamente para ``(papel, decisao)``."""
    _validar_parametros_basicos(papel, decisao, "minima")
    cats = tuple(
        c
        for c in CATEGORIAS_OOD_CATALOGO
        if c.decisao_alvo == decisao and papel in c.papeis_autorizados
    )
    if not cats:
        raise ValueError(f"nenhuma categoria OOD disponível para papel={papel!r}, decisao={decisao!r}")
    return cats
