"""Testes de caracterização do saneamento estrutural da Onda 3."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from epidemai.aplicacao.contratos import OrquestradorChatProtocol, SubpedidoRoteamento
from epidemai.aplicacao.orquestrador_chat import OrquestradorChat
from epidemai.consultas.catalogo import Catalogo
from epidemai.consultas.escopo import avaliar_escopo_e_planejar
from epidemai.core.contratos import criar_envelope_resposta
from epidemai.core.texto import normalizar_texto, remover_acentos


def test_core_texto_e_consultas_fabrica_nao_importam_ml_ou_web() -> None:
    codigo = """
import sys
import epidemai.core.texto
import epidemai.consultas.fabrica
proibidos = {'torch', 'transformers', 'sentence_transformers', 'fastapi', 'starlette'}
carregados = {m for m in sys.modules if m in proibidos or any(m.startswith(p + '.') for p in proibidos)}
assert not carregados, sorted(carregados)
"""
    raiz = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-c", codigo],
        env=dict(os.environ, PYTHONPATH=str(raiz / "src")),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert remover_acentos("São Paulo") == "Sao Paulo"
    assert normalizar_texto("  Mossoró  ") == "mossoro"


def test_aliases_numericos_declarativos_e_nao_hardcoded() -> None:
    cat_sem_alias = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "total",
                    "descricao": "Total de casos.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/summary",
                    "parametros": {
                        "idade_min": {"tipo": "inteiro", "nome_http": "idade_min", "minimo": 0, "maximo": 130, "obrigatorio": False},
                        "idade_max": {"tipo": "inteiro", "nome_http": "idade_max", "minimo": 0, "maximo": 130, "obrigatorio": False},
                    },
                    "campo_resultado": "total",
                    "rotulo": "Total",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                }
            ]
        }
    )
    pl_sem = avaliar_escopo_e_planejar("Quantos idosos?", cat_sem_alias, cat_sem_alias.operacoes[0], [], [], {})
    assert "idade_min" not in pl_sem.argumentos

    cat_com_alias = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "total",
                    "descricao": "Total de casos.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/summary",
                    "parametros": {
                        "idade_min": {
                            "tipo": "inteiro",
                            "nome_http": "idade_min",
                            "minimo": 0,
                            "maximo": 130,
                            "obrigatorio": False,
                            "aliases_numericos": {"idosos": 65, "idoso": 65},
                        },
                    },
                    "campo_resultado": "total",
                    "rotulo": "Total",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                    "shadow_labels": {"extra_provedor": "categoria especial"},
                }
            ]
        }
    )
    op = cat_com_alias.operacoes[0]
    assert op.shadow_labels == {"extra_provedor": "categoria especial"}
    pl_com = avaliar_escopo_e_planejar("Quantos idosos?", cat_com_alias, op, [], [], {})
    assert pl_com.acao == "consultar"
    assert pl_com.argumentos == {"idade_min": 65}


def test_multiplos_anos_anteriores_a_2010_disparam_clarificar() -> None:
    cat = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "livros",
                    "descricao": "Livros publicados.",
                    "recorte_publico": "Acervo geral.",
                    "url": "http://127.0.0.1:9999/livros",
                    "parametros": {
                        "ano": {"tipo": "inteiro", "nome_http": "ano", "minimo": 1900, "maximo": 2030, "obrigatorio": False},
                    },
                    "campo_resultado": "total",
                    "rotulo": "Livros",
                    "unidade": "livros",
                    "fonte": "provedor-teste",
                    "granularidade_temporal": "ano",
                }
            ]
        }
    )
    pl = avaliar_escopo_e_planejar("Quantos livros em 1995 e 1998?", cat, cat.operacoes[0], [], [], {})
    assert pl.acao in ("clarificar", "nao_suportado")


def test_criar_envelope_resposta_e_protocolo_orquestrador() -> None:
    env = criar_envelope_resposta("ok", selo="DADO_PARCIAL", rota="CONSULTAR", motivo="consulta_confirmada")
    assert env["selo"] == "DADO_PARCIAL"
    assert env["rota"] == "CONSULTAR"
    assert env["guard"]["aprovado"] is True
    assert isinstance(OrquestradorChat(lambda: None, None), OrquestradorChatProtocol)  # type: ignore[arg-type]
    assert SubpedidoRoteamento(id="c0", texto="x", decisao="executar").id == "c0"
