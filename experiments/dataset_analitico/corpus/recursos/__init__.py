"""Fachada pública do catálogo semântico, localidades IBGE (lazy), âncoras documentais e sorteio."""

from __future__ import annotations

from typing import Any

from . import localidades as _localidades_mod
from .agravos import (
    AGRAVOS_CATALOGO,
    AGRAVOS_POR_NOME,
    AGRAVOS_SEM_BAIRRO_EXPORT,
    CANAL_POR_ESTILO,
    DECISOES_VALIDAS_K5,
    DENSIDADES_SLOTS,
    ESTILOS_SUPERFICIE,
    EXCLUSOES_METRICA_POR_AGRAVO,
    EXCLUSOES_METRICA_POR_GRUPO_SINDROMICO,
    EXCLUSOES_METRICA_SUBGRUPO,
    EXPRESSOES_CONECTIVO_EXPLICITO_PROIBIDAS_IMPLICITA,
    GRANULARIDADES_BAIRRO,
    GRANULARIDADES_SEM_DENOMINADOR_POPULACIONAL,
    METRICAS_EXECUCAO,
    METRICAS_TAXA_POPULACIONAL,
    MODOS_RELACAO_DISCURSO,
    PAPEIS_OFICIAIS_RECURSOS,
    PERFIS_AGRAVOS,
    PESOS_PARTICIONAMENTO_PADRAO,
    SUBGRUPOS_CATALOGO,
    SUBGRUPOS_EPIDEMIO,
    SUBGRUPOS_POR_TEXTO,
    SUBGRUPOS_SEM_DENOMINADOR_POPULACIONAL,
    PerfilAgravo,
    SubgrupoCatalogo,
    combinacao_executar_compativel,
)
from .ancoras_documentais import (
    AncoraDocumental,
    AncoraManualDisjunta,
    auditar_particionamento_manuais,
    particionar_paragrafos_manuais_por_papel,
)
from .clarificacao_ood import (
    _SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE,
    CATEGORIAS_OOD_CATALOGO,
    CATEGORIAS_OOD_POR_CODIGO,
    ESPECIFICACOES_INTENCAO_K5,
    MOTIVOS_CLARIFICAR,
    MOTIVOS_CLARIFICAR_CATALOGO,
    MOTIVOS_FORA_ESCOPO,
    MOTIVOS_NAO_RESPONDIVEL,
    PERIODOS_DISJUNTOS_POR_PAPEL,
    SLOTS_DEFAULTAVEIS_EXECUTAR,
    SLOTS_OBRIGATORIOS_EXECUTAR,
    TIPOS_AMBIGUIDADE_CLARIFICAR,
    CategoriaOOD,
    ContextoOperacional,
    EspecificacaoIntencao,
    MotivoClarificar,
    PerfilRealizacao,
    categorias_ood_para_papel,
    construir_perfil_realizacao,
    obter_motivos_ood,
)
from .localidades import (
    UFS_DISJUNTAS_POR_PAPEL,
    LocalidadeCatalogo,
    detectar_qualquer_local_texto,
    detectar_vazamento_local_texto,
    obter_catalogo_localidades,
    obter_locais_disjuntos_por_papel,
    obter_meta_catalogo_localidades,
    sortear_local_estratificado,
)
from .sorteio import (
    ValidadoresRecursos,
    _sortear_subgrupo_dois_estagios,
    sortear_combinacao_slots,
)

_LAZY_LOCALIDADES = frozenset(
    {"LOCALIDADES_CATALOGO", "CATALOGO_LOCALIDADES_META", "LOCAIS_DISJUNTOS_POR_PAPEL"},
)


def __getattr__(nome: str) -> Any:
    if nome in _LAZY_LOCALIDADES:
        return getattr(_localidades_mod, nome)
    raise AttributeError(f"module {__name__!r} has no attribute {nome!r}")


__all__ = [
    "AGRAVOS_CATALOGO",
    "AGRAVOS_POR_NOME",
    "AGRAVOS_SEM_BAIRRO_EXPORT",
    "AncoraDocumental",
    "AncoraManualDisjunta",
    "CANAL_POR_ESTILO",
    "CATEGORIAS_OOD_CATALOGO",
    "CATEGORIAS_OOD_POR_CODIGO",
    "CategoriaOOD",
    "ContextoOperacional",
    "DECISOES_VALIDAS_K5",
    "DENSIDADES_SLOTS",
    "ESPECIFICACOES_INTENCAO_K5",
    "ESTILOS_SUPERFICIE",
    "EXCLUSOES_METRICA_POR_AGRAVO",
    "EXCLUSOES_METRICA_POR_GRUPO_SINDROMICO",
    "EXCLUSOES_METRICA_SUBGRUPO",
    "EXPRESSOES_CONECTIVO_EXPLICITO_PROIBIDAS_IMPLICITA",
    "EspecificacaoIntencao",
    "GRANULARIDADES_BAIRRO",
    "GRANULARIDADES_SEM_DENOMINADOR_POPULACIONAL",
    "LocalidadeCatalogo",
    "METRICAS_EXECUCAO",
    "METRICAS_TAXA_POPULACIONAL",
    "MODOS_RELACAO_DISCURSO",
    "MOTIVOS_CLARIFICAR",
    "MOTIVOS_CLARIFICAR_CATALOGO",
    "MOTIVOS_FORA_ESCOPO",
    "MOTIVOS_NAO_RESPONDIVEL",
    "MotivoClarificar",
    "PAPEIS_OFICIAIS_RECURSOS",
    "PERFIS_AGRAVOS",
    "PERIODOS_DISJUNTOS_POR_PAPEL",
    "PESOS_PARTICIONAMENTO_PADRAO",
    "PerfilAgravo",
    "PerfilRealizacao",
    "SLOTS_DEFAULTAVEIS_EXECUTAR",
    "SLOTS_OBRIGATORIOS_EXECUTAR",
    "SUBGRUPOS_CATALOGO",
    "SUBGRUPOS_EPIDEMIO",
    "SUBGRUPOS_POR_TEXTO",
    "SUBGRUPOS_SEM_DENOMINADOR_POPULACIONAL",
    "SubgrupoCatalogo",
    "TIPOS_AMBIGUIDADE_CLARIFICAR",
    "UFS_DISJUNTAS_POR_PAPEL",
    "ValidadoresRecursos",
    "_SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE",
    "_sortear_subgrupo_dois_estagios",
    "auditar_particionamento_manuais",
    "categorias_ood_para_papel",
    "combinacao_executar_compativel",
    "construir_perfil_realizacao",
    "detectar_qualquer_local_texto",
    "detectar_vazamento_local_texto",
    "obter_catalogo_localidades",
    "obter_locais_disjuntos_por_papel",
    "obter_meta_catalogo_localidades",
    "obter_motivos_ood",
    "particionar_paragrafos_manuais_por_papel",
    "sortear_combinacao_slots",
    "sortear_local_estratificado",
]
