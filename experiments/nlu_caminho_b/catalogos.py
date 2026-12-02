"""Catálogos declarativos de teste validados contra epidemai.consultas.catalogo."""

from __future__ import annotations

from typing import Any

from epidemai.consultas.catalogo import Catalogo

_CAT_SRAG_MINIMO_DICT: dict[str, Any] = {
    "operacoes": [
        {
            "id": "contagem_notificacoes",
            "descricao": "Total de notificações de SRAG em um único ano epidemiológico.",
            "recorte_publico": (
                "Notificações de SRAG relacionadas a Mossoró por município de notificação ou residência; "
                "ano epidemiológico referente a DT_SIN_PRI; sem recortes por sexo, faixa etária, UTI, "
                "óbito, raça/cor ou outros municípios."
            ),
            "url": "http://127.0.0.1:9999/summary",
            "parametros": {
                "ano": {"tipo": "inteiro", "nome_http": "years", "minimo": 2019, "maximo": 2025},
            },
            "fixos": {"base": "notificados"},
            "campo_resultado": "total",
            "rotulo": "Notificações de SRAG",
            "unidade": "notificações",
            "fonte": "Painel SRAG de teste",
        }
    ]
}

_CAT_MULTI_FORMAL_DICT: dict[str, Any] = {
    "operacoes": [
        {
            "id": "contagem_dengue_uf_ano",
            "descricao": "Contagem total de casos notificados de dengue por unidade federativa e ano civil.",
            "recorte_publico": (
                "Casos notificados de dengue agregados por UF e ano civil; sem estratificação por "
                "sexo, idade, hospitalização, sorotipo ou bairro."
            ),
            "url": "http://127.0.0.1:9999/dengue",
            "parametros": {
                "uf": {
                    "tipo": "texto",
                    "nome_http": "uf",
                    "enum": ["RN", "PB", "CE", "PE", "BA", "SP", "RJ"],
                },
                "ano": {"tipo": "inteiro", "nome_http": "year", "minimo": 2020, "maximo": 2025},
            },
            "fixos": {},
            "campo_resultado": "total",
            "rotulo": "Notificações de dengue",
            "unidade": "casos",
            "fonte": "Painel Arboviroses de teste",
        },
        {
            "id": "internacoes_respiratorias_mes",
            "descricao": "Total nacional de internações respiratórias registradas em determinado mês e ano.",
            "recorte_publico": (
                "Internações respiratórias agregadas no Brasil por ano e mês; sem recorte por "
                "município, UTI, sexo ou desfecho."
            ),
            "url": "http://127.0.0.1:9999/internacoes",
            "parametros": {
                "ano": {"tipo": "inteiro", "nome_http": "year", "minimo": 2020, "maximo": 2025},
                "mes": {"tipo": "inteiro", "nome_http": "month", "minimo": 1, "maximo": 12},
            },
            "fixos": {},
            "campo_resultado": "total",
            "rotulo": "Internações respiratórias",
            "unidade": "internações",
            "fonte": "Painel Hospitalar de teste",
        },
        {
            "id": "doses_vacina_faixa",
            "descricao": "Total de doses aplicadas contra influenza por faixa etária agregada e ano.",
            "recorte_publico": (
                "Doses aplicadas de vacina contra influenza no Brasil por faixa etária (criancas, "
                "adultos, idosos) e ano; sem recorte por município, dose específica ou fabricante."
            ),
            "url": "http://127.0.0.1:9999/vacinas",
            "parametros": {
                "faixa_etaria": {
                    "tipo": "texto",
                    "nome_http": "age_group",
                    "enum": ["criancas", "adultos", "idosos"],
                },
                "ano": {"tipo": "inteiro", "nome_http": "year", "minimo": 2021, "maximo": 2025},
            },
            "fixos": {},
            "campo_resultado": "total",
            "rotulo": "Doses aplicadas",
            "unidade": "doses",
            "fonte": "Painel Imunizações de teste",
        },
        {
            "id": "boletins_surto_ativos",
            "descricao": "Quantidade de boletins epidemiológicos de surto para um agravo específico.",
            "recorte_publico": (
                "Contagem de boletins de surto por agravo e indicador booleano apenas_ativos; "
                "sem detalhe por município, número de casos ou óbitos."
            ),
            "url": "http://127.0.0.1:9999/boletins",
            "parametros": {
                "agravo": {
                    "tipo": "texto",
                    "nome_http": "disease",
                    "enum": ["sarampo", "meningite", "hepatite_a", "colera"],
                },
                "apenas_ativos": {"tipo": "booleano", "nome_http": "active_only"},
            },
            "fixos": {},
            "campo_resultado": "total",
            "rotulo": "Boletins de surto",
            "unidade": "boletins",
            "fonte": "Painel Alertas de teste",
        },
    ]
}

_CAT_MULTI_CONCISO_DICT: dict[str, Any] = {
    "operacoes": [
        {
            "id": "contagem_dengue_uf_ano",
            "descricao": "Casos de dengue por UF e ano.",
            "recorte_publico": "Dengue por UF e ano.",
            "url": "http://127.0.0.1:9999/dengue",
            "parametros": {
                "uf": {
                    "tipo": "texto",
                    "nome_http": "uf",
                    "enum": ["RN", "PB", "CE", "PE", "BA", "SP", "RJ"],
                },
                "ano": {"tipo": "inteiro", "nome_http": "year", "minimo": 2020, "maximo": 2025},
            },
            "fixos": {},
            "campo_resultado": "total",
            "rotulo": "Dengue",
            "unidade": "casos",
            "fonte": "Painel Arboviroses de teste",
        },
        {
            "id": "internacoes_respiratorias_mes",
            "descricao": "Internações respiratórias por ano e mês.",
            "recorte_publico": "Internações respiratórias no Brasil por ano/mês.",
            "url": "http://127.0.0.1:9999/internacoes",
            "parametros": {
                "ano": {"tipo": "inteiro", "nome_http": "year", "minimo": 2020, "maximo": 2025},
                "mes": {"tipo": "inteiro", "nome_http": "month", "minimo": 1, "maximo": 12},
            },
            "fixos": {},
            "campo_resultado": "total",
            "rotulo": "Internações",
            "unidade": "internações",
            "fonte": "Painel Hospitalar de teste",
        },
        {
            "id": "doses_vacina_faixa",
            "descricao": "Doses de vacina influenza por faixa etária e ano.",
            "recorte_publico": "Vacina influenza por faixa etária e ano.",
            "url": "http://127.0.0.1:9999/vacinas",
            "parametros": {
                "faixa_etaria": {
                    "tipo": "texto",
                    "nome_http": "age_group",
                    "enum": ["criancas", "adultos", "idosos"],
                },
                "ano": {"tipo": "inteiro", "nome_http": "year", "minimo": 2021, "maximo": 2025},
            },
            "fixos": {},
            "campo_resultado": "total",
            "rotulo": "Doses",
            "unidade": "doses",
            "fonte": "Painel Imunizações de teste",
        },
        {
            "id": "boletins_surto_ativos",
            "descricao": "Boletins de surto por agravo e filtro apenas_ativos.",
            "recorte_publico": "Boletins por agravo e apenas_ativos.",
            "url": "http://127.0.0.1:9999/boletins",
            "parametros": {
                "agravo": {
                    "tipo": "texto",
                    "nome_http": "disease",
                    "enum": ["sarampo", "meningite", "hepatite_a", "colera"],
                },
                "apenas_ativos": {"tipo": "booleano", "nome_http": "active_only"},
            },
            "fixos": {},
            "campo_resultado": "total",
            "rotulo": "Boletins",
            "unidade": "boletins",
            "fonte": "Painel Alertas de teste",
        },
    ]
}


def obter_catalogo(catalogo_id: str, variante: str = "formal") -> Catalogo:
    """Retorna uma instância validada de Catalogo para o ID e variante informados."""
    if catalogo_id == "cat_srag_minimo":
        return Catalogo.model_validate(_CAT_SRAG_MINIMO_DICT)
    if catalogo_id == "cat_multi_vigilancia":
        bruto = _CAT_MULTI_CONCISO_DICT if variante == "conciso" else _CAT_MULTI_FORMAL_DICT
        return Catalogo.model_validate(bruto)
    raise ValueError(f"catalogo_id desconhecido: {catalogo_id}")


def listar_catalogos() -> dict[str, Catalogo]:
    """Retorna os três catálogos de referência validados."""
    return {
        "cat_srag_minimo": obter_catalogo("cat_srag_minimo"),
        "cat_multi_vigilancia_formal": obter_catalogo("cat_multi_vigilancia", "formal"),
        "cat_multi_vigilancia_conciso": obter_catalogo("cat_multi_vigilancia", "conciso"),
    }
