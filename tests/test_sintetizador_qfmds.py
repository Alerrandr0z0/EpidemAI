"""Testes unitários do sintetizador documental sem LLM (QFMDS + Colibri + MMR)."""
from __future__ import annotations

import numpy as np
import pytest

from epidemai.core.config import Settings
from epidemai.rag.contratos import ClienteLLMProtocol
from epidemai.rag.geracao.contexto import SEM_RESPOSTA
from epidemai.rag.geracao.guard import CitationGuard
from epidemai.rag.geracao.llm_client import montar_mensagens
from epidemai.rag.geracao.sintetizador_qfmds import SintetizadorQFMDS
from epidemai.rag.pipeline import RagPipeline


class _EmbFake:
    def encode(self, textos, normalize_embeddings=True, prompt_name=None):
        _ = (normalize_embeddings, prompt_name)
        vecs = []
        for t in textos:
            low = t.lower()
            if "24 horas" in low or "prazo" in low or "notific" in low:
                vecs.append([1.0, 0.0, 0.0])
            elif "dengue" in low or "febre" in low:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)


def test_qfmds_implementa_protocolo_e_warmup() -> None:
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: _EmbFake())
    assert isinstance(s, ClienteLLMProtocol)
    assert s.disponivel() is True
    assert s.chat([{"role": "user", "content": "ok"}], max_tokens=1) == "ok"


def test_qfmds_seleciona_evidencia_remove_duplicata_e_passa_citation_guard() -> None:
    contexto = (
        "[Fonte 1] Guia de Vigilância › SRAG › Notificação\n"
        "A notificação de casos de SRAG hospitalizados e óbitos deve ser realizada em até 24 horas "
        "a partir da suspeita inicial. Informações administrativas gerais do sistema.\n\n---\n\n"
        "[Fonte 2] Guia Integrado › SRAG › Fluxo\n"
        "A notificação de casos de SRAG hospitalizados e óbitos deve ser realizada em até 24 horas "
        "a partir da suspeita inicial. A ficha do SIVEP-Gripe deve ser preenchida completamente."
    )
    pergunta = "Qual o prazo para notificar um caso de SRAG?"
    msgs = montar_mensagens(pergunta, contexto, [], "Instruções.")
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: _EmbFake())

    resp = s.chat(msgs)
    assert "24 horas" in resp
    assert "[Fonte 1]" in resp
    # Deduplicação MMR: a frase repetida não deve aparecer duas vezes
    assert resp.lower().count("em até 24 horas") == 1
    veredito = CitationGuard(contexto).verificar(resp)
    assert veredito.aprovado is True

    # Stream entrega exatamente o mesmo conteúdo
    stream_txt = "".join(s.chat_stream(msgs))
    assert stream_txt == resp


def test_qfmds_sem_contexto_devolve_sem_resposta() -> None:
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: _EmbFake())
    assert s.chat([{"role": "user", "content": "Pergunta sem contexto"}]) == SEM_RESPOSTA


def test_settings_e_pipeline_selecionam_modo_qfmds() -> None:
    assert Settings().geracao_modo == "llm"
    with pytest.raises(ValueError, match="geracao_modo inválido"):
        Settings(geracao_modo="invalido")

    from types import SimpleNamespace

    cfg = Settings(geracao_modo="qfmds")
    p = RagPipeline(cfg, retriever=SimpleNamespace(embeddings_carregados=True))
    assert isinstance(p.llm, SintetizadorQFMDS)
    assert p.status()["geracao_modo"] == "qfmds"
    assert p.llm_disponivel() is True


def test_cliente_geracao_auto_faz_fallback_para_qfmds_em_llm_indisponivel() -> None:
    from types import SimpleNamespace
    from epidemai.rag.geracao.llm_client import LlmIndisponivel
    from epidemai.rag.geracao.sintetizador_qfmds import ClienteGeracaoAuto

    class _LlmFora:
        def disponivel(self, timeout: float = 5.0) -> bool:
            _ = timeout
            return False

        def chat(self, mensagens, max_tokens: int = 2048, *, deadline=None) -> str:
            _ = (mensagens, max_tokens, deadline)
            raise LlmIndisponivel("offline")

        def chat_stream(self, mensagens, max_tokens: int = 2048, *, deadline=None):
            _ = (mensagens, max_tokens, deadline)
            raise LlmIndisponivel("offline")
            yield ""

    fallback = SintetizadorQFMDS(obter_modelo_embedding=lambda: _EmbFake())
    auto = ClienteGeracaoAuto(_LlmFora(), fallback)
    assert auto.disponivel() is True
    assert auto.llm_primario_disponivel() is False

    contexto = (
        "[Fonte 1] Guia › SRAG\n"
        "A notificação de casos de SRAG deve ser realizada em até 24 horas a partir da suspeita."
    )
    msgs = montar_mensagens("Qual o prazo para notificar SRAG?", contexto, [], "Instruções.")
    assert "24 horas" in auto.chat(msgs)
    assert "24 horas" in "".join(auto.chat_stream(msgs))

    cfg = Settings(geracao_modo="auto")
    p = RagPipeline(cfg, retriever=SimpleNamespace(embeddings_carregados=True))
    assert isinstance(p.llm, ClienteGeracaoAuto)
    assert p.status()["geracao_modo"] == "auto"


def test_qfmds_filtra_referencia_quadro_e_outro_agravo() -> None:
    contexto = (
        "[Fonte 1] Guia › Dengue\n"
        "A indicação para esse grupo está destacada no Quadro 15.\n"
        "Caso suspeito de dengue é o indivíduo com febre entre 2 e 7 dias.\n"
        "Óbito por chikungunya é todo paciente que morreu por chikungunya."
    )
    msgs = montar_mensagens("Qual a definição de caso de dengue?", contexto, [], "Instruções.")
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: _EmbFake())
    resp = s.chat(msgs)
    assert "Quadro 15" not in resp
    assert "chikungunya" not in resp.lower()
    assert "febre entre 2 e 7 dias" in resp


def test_qfmds_tabela_linearizada_e_normalizacao_padding():
    from epidemai.rag.geracao.contexto import _normalizar_tabelas_markdown

    tabela_padded = (
        "| Agravo                    | Prazo de notificação         |\n"
        "| ------------------------- | ---------------------------- |\n"
        "| SRAG                      | 24 horas                     |\n"
    )
    compacta = _normalizar_tabelas_markdown(tabela_padded)
    assert len(compacta) < len(tabela_padded)
    assert "| SRAG | 24 horas |" in compacta

    ctx = f"[Fonte 1] Guia › 1.3 SISTEMAS DE VIGILÂNCIA\n{compacta}"
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: None)
    resp = s.sintetizar("Qual o prazo para notificar um caso de SRAG?", ctx)
    assert "24 horas" in resp
    assert "Prazo de notificação" in resp
    assert "[Fonte 1]" in resp


def test_qfmds_lista_itens_curtos_com_lead_in_preservados():
    ctx = (
        "[Fonte 1] Guia › 3.7.1 VACINAÇÃO › INDICAÇÃO\n"
        "Grupos prioritários para vacinação contra influenza:\n"
        "- Gestantes.\n"
        "- Idosos.\n"
        "- Puérperas.\n"
        "- Crianças de 6 meses a menores de 6 anos.\n"
        "- Trabalhadores da saúde.\n"
    )
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: None)
    resp = s.sintetizar("Quais grupos de risco devem ser vacinados contra influenza?", ctx)
    assert "Gestantes" in resp
    assert "Idosos" in resp
    assert "Puérperas" in resp
    assert "Grupos prioritários" in resp


def test_qfmds_manejo_lista_numerada_e_citation_guard():
    from epidemai.rag.geracao.guard import CitationGuard

    ctx = (
        "[Fonte 1] Guia › LEPTOSPIROSE › MANEJO CLÍNICO\n"
        "Conduta em casos graves de leptospirose:\n"
        "1. Internar imediatamente o paciente em unidade de terapia intensiva.\n"
        "2. Iniciar antibioticoterapia endovenosa com penicilina cristalina.\n"
        "3. Monitorar função renal e balanço hídrico rigoroso.\n"
        "4. Avaliar necessidade de suporte ventilatório mecânico.\n"
        "5. Controlar distúrbios eletrolíticos e acidose metabólica.\n"
        "6. Acompanhar sinais de hemorragia pulmonar.\n"
    )
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: None)
    resp = s.sintetizar("Como deve ser feito o manejo clínico de casos graves de leptospirose?", ctx)
    assert "1. Internar imediatamente" in resp
    assert "2. Iniciar antibioticoterapia" in resp
    assert "6. Acompanhar sinais" in resp

    # Mesmo quando o contexto original não tem o número '6' no texto (ex.: lista com bullets),
    # marcadores ordinais de início de linha não devem gerar falso positivo no CitationGuard.
    guard = CitationGuard("[Fonte 1] Internar o paciente e acompanhar sinais de hemorragia pulmonar.")
    veredito = guard.verificar("6. Acompanhar sinais de hemorragia pulmonar [Fonte 1].")
    assert veredito.aprovado is True
    # Números no corpo da frase continuam exigindo lastro
    veredito_aluc = guard.verificar("6. Administrar 500 mg de dipirona [Fonte 1].")
    assert veredito_aluc.aprovado is False
    assert "500" in veredito_aluc.numeros_sem_lastro


def test_qfmds_embeddings_precomputados_int8_e_zero_encode_online(tmp_path):
    import sqlite3
    import numpy as np
    from epidemai.core.config import Settings
    from epidemai.rag.geracao.sintetizador_qfmds import (
        _dequantizar_int8,
        _quantizar_int8,
        precomputar_embeddings_unidades,
    )

    # 1. Fidelidade de quantização int8
    rng = np.random.default_rng(42)
    v = rng.normal(size=128).astype(np.float32)
    v /= np.linalg.norm(v)
    scale, blob = _quantizar_int8(v)
    v_rec = _dequantizar_int8(blob, scale)
    assert float(np.dot(v, v_rec)) > 0.999

    # 2. Banco SQLite temporário com chunks + pré-computação
    db = tmp_path / "mini.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE chunks (id INTEGER PRIMARY KEY, guide TEXT, capitulo TEXT, titulo TEXT, corpo TEXT)"
    )
    conn.execute(
        "INSERT INTO chunks VALUES (1, 'Guia', 'Cap', 'Vacinação', ?)",
        (
            "Grupos prioritários para vacinação contra influenza:\n"
            "- Gestantes.\n"
            "- Idosos.\n"
            "- Puérperas.\n",
        ),
    )
    conn.commit()
    conn.close()

    chamadas: list[tuple[str | None, int]] = []

    class _FakeEmbedder:
        def encode(self, textos, normalize_embeddings=True, prompt_name=None):
            chamadas.append((prompt_name, len(textos)))
            out = np.ones((len(textos), 16), dtype=np.float32)
            out /= np.linalg.norm(out, axis=-1, keepdims=True)
            return out

    emb = _FakeEmbedder()
    n_ins = precomputar_embeddings_unidades(db, emb, batch_size=8)
    assert n_ins == 3
    chamadas.clear()

    cfg = Settings(index_db=db)
    s = SintetizadorQFMDS(cfg=cfg, obter_modelo_embedding=lambda: emb)
    ctx = (
        "[Fonte 1] Guia › Cap › Vacinação\n"
        "Grupos prioritários para vacinação contra influenza:\n"
        "- Gestantes.\n"
        "- Idosos.\n"
        "- Puérperas.\n"
    )
    resp = s.sintetizar("Quais grupos de risco devem ser vacinados contra influenza?", ctx)
    assert "Gestantes" in resp
    assert "Idosos" in resp
    # Nenhuma chamada 'document' online: apenas 1 chamada 'query'!
    assert chamadas == [("query", 1)]

    # Verifica tabela unidades_chunks (Parent-Child)
    conn_v = sqlite3.connect(str(db))
    n_vinc = conn_v.execute("SELECT COUNT(*) FROM unidades_chunks WHERE chunk_id = 1").fetchone()[0]
    conn_v.close()
    assert n_vinc == 3


def test_qfmds_realizacao_facetada_e_gate_numerico():
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: None)
    # 1. Duas fontes distintas devem aparecer separadas por subtítulo de seção
    ctx_multi = (
        "[Fonte 1] Guia › DENGUE › CASO DESCARTADO\n"
        "Critérios de descarte:\n"
        "- Diagnóstico laboratorial negativo para dengue e positivo para outra doença.\n"
        "\n---\n\n"
        "[Fonte 2] Guia › DENGUE › CASO CONFIRMADO\n"
        "Critérios laboratoriais de caso confirmado de dengue:\n"
        "- ELISA NS1 reagente para dengue.\n"
    )
    resp = s.sintetizar("Quais são os critérios de definição de caso de dengue?", ctx_multi)
    r_low = resp.lower()
    assert "caso confirmado" in r_low
    assert "caso descartado" in r_low
    assert r_low.index("caso confirmado") < r_low.index("caso descartado")

    # 2. Gate de respondibilidade: pergunta de prazo sem número nos trechos
    ctx_sem_num = (
        "[Fonte 1] Guia › VIGILÂNCIA › NOTIFICAÇÃO\n"
        "Os casos graves deverão ser notificados individualmente no sistema oficial de vigilância.\n"
    )
    resp_num = s.sintetizar("Qual o prazo para notificar um caso de SRAG?", ctx_sem_num)
    assert "não informam explicitamente o prazo ou valor numérico" in resp_num


def test_qfmds_filtro_ruido_stemming_editorial_e_marcador_orfao():
    from epidemai.rag.geracao.sintetizador_qfmds import (
        _bm25_local,
        _eh_ruido_ou_cabecalho_solto,
        _tokens_stem,
    )

    # 1. Conjunção "e" não deve ser confundida com verbo "é"; legendas e cabeçalhos devem ser filtrados
    assert _eh_ruido_ou_cabecalho_solto("Categorias de risco clínico e indicações para vacinação contra influenza") is True
    assert _eh_ruido_ou_cabecalho_solto("QUADRO 15 - Grupos prioritários para vacinação") is True
    assert _eh_ruido_ou_cabecalho_solto("GUIA DE VIGILÂNCIA INTEGRADA DA COVID-19") is True
    assert _eh_ruido_ou_cabecalho_solto("A vacina influenza utilizada no Brasil é a trivalente.") is False

    # 2. Stemming PT-BR casa "vacinados" e "vacinação"
    q_toks = _tokens_stem("Quais grupos devem ser vacinados?")
    u_toks = [_tokens_stem("Grupos prioritários para vacinação contra influenza")]
    assert float(_bm25_local(q_toks, u_toks)[0]) > 0.0

    # 3. Compressão editorial segura + reparo de marcador órfão + polaridade grave vs leve
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: None)
    ctx = (
        "[Fonte 1] Guia › Leptospirose › ASSISTÊNCIA MÉDICA AO PACIENTE\n"
        "Por isso, deve ocorrer hospitalização imediata dos casos graves (Brasil, 2022c).\n"
        "\n---\n\n"
        "[Fonte 2] Guia › Leptospirose › Amoxicilina:\n"
        "Conduta em casos leves de leptospirose:\n"
        "1. Doxiciclina 100 mg VO (50 mg/kg/dia em crianças) OU\n"
    )
    resp = s.sintetizar("Como deve ser feito o manejo clínico de casos graves de leptospirose?", ctx)
    assert "Deve ocorrer hospitalização imediata" in resp
    assert "(Brasil, 2022c)" not in resp
    assert "(50 mg/kg/dia em crianças)" in resp
    assert not resp.strip().endswith("OU.")
