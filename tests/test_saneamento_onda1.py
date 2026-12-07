"""Testes de caracterização do saneamento da Onda 1."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from epidemai.aplicacao.orquestrador_chat import OrquestradorChat
from epidemai.core.config import Settings
from epidemai.core.telemetria import _registrar
from epidemai.rag.geracao.contexto import SEM_RESPOSTA
from epidemai.rag.geracao.guard import CitationGuard
from epidemai.rag.geracao.llm_client import _higienizar_historico_documental


def test_sem_resposta_nao_cita_mossoro_nem_dashboard() -> None:
    baixo = SEM_RESPOSTA.lower()
    assert "mossor" not in baixo
    assert "dashboard" not in baixo


def test_higienizar_historico_aceita_selo_e_formato_canonico() -> None:
    hist = [
        {"role": "user", "content": "Quantos casos em 2024?"},
        {"role": "assistant", "content": "Total: 10.", "selo": "DADO_PARCIAL"},
        {"role": "user", "content": "E em 2025?"},
        {
            "role": "assistant",
            "content": (
                "Total: **12 casos**.\n"
                "Restrições fixas do provedor: Brasil\n"
                "Parâmetros desta consulta: {\"ano\": 2025}.\n"
                "Fonte: provedor-teste."
            ),
        },
        {"role": "user", "content": "O que é SG?"},
        {"role": "assistant", "content": "Síndrome Gripal é quadro leve."},
    ]
    limpo = _higienizar_historico_documental(hist)
    assert limpo[1]["content"] == "[Consulta analítica sobre dados locais]"
    assert limpo[3]["content"] == "[Consulta analítica sobre dados locais]"
    assert limpo[5]["content"] == "Síndrome Gripal é quadro leve."


def test_telemetria_preserva_selo_dado_parcial(tmp_path) -> None:
    from datetime import date

    log_base = tmp_path / "trafego.jsonl"
    _registrar(log_base, "sal-teste", {"rota": "perguntar", "selo": "DADO_PARCIAL", "concluiu": True})
    log_real = tmp_path / f"trafego-{date.today():%Y-%m-%d}.jsonl"
    linha = json.loads(log_real.read_text(encoding="utf-8").strip())
    assert linha["selo"] == "DADO_PARCIAL"


def test_confirmacao_consulta_falha_fechado_quando_provedor_nulo() -> None:
    orq = OrquestradorChat(
        lambda: SimpleNamespace(indice_ok=True, erro_indice=None),  # type: ignore[arg-type]
        SimpleNamespace(obter=lambda: None),  # type: ignore[arg-type]
    )
    prep = orq.preparar("confirma", [], tem_imagem=False, confirmacao_consulta="tok-123")
    assert prep.modo == "consulta"
    assert prep.resposta_consulta is not None
    assert prep.resposta_consulta["rota"] == "CLARIFICAR"
    assert prep.resposta_consulta["motivo"] == "confirmation_invalid"


def test_guard_mantem_citacao_explicitada() -> None:
    guard = CitationGuard("[Fonte 1] febre e tosse.")
    veredito = guard.verificar("Segundo os guias [Fonte 3], há febre")
    assert veredito.aprovado is True


def test_settings_encoder_exige_nlu_ativo() -> None:
    with pytest.raises(ValueError, match="nlu_ativo=True"):
        Settings(planejador_modo="encoder", nlu_ativo=False)
