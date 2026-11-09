"""Invariantes reais das projeções, sem depender de modelos neurais."""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from experiments.dataset_analitico.contratos import Exemplo
from experiments.dataset_analitico.exportacao import (
    AlvoSemantico, Politica, construir_alvo, construir_entrada, exportar_generativo,
)


@pytest.fixture
def politica():
    return Politica(id="sivep_nlu_piloto_02", texto="Somente consultas descritivas.")


@pytest.fixture
def exemplo():
    return Exemplo(id="sintetico", familia_id="fam", pergunta="Quantos residentes em Mossoró?",
                   categoria="contagem_filtros", evidencia_ids=["ev"], decisao="executar",
                   interpretacao={"escopo": "registros_srag", "metrica": "contagem", "filtros": {
                       "campo": "municipio_residencia", "operador": "eq", "valor": "Mossoró"}},
                   motivo="JUSTIFICATIVA_NAO_E_ENTRADA",
                   revisao={"estado": "conferido_documentalmente", "responsavel": "agente_teste", "metodo": "fixture"})


def test_entrada_tem_apenas_pergunta_contexto_politica(exemplo, politica):
    entrada = construir_entrada(exemplo, politica).model_dump()
    assert set(entrada) == {"pergunta", "contexto", "politica"}
    assert entrada["pergunta"] == "Quantos residentes em Mossoró?"
    assert entrada["contexto"] == []
    assert entrada["politica"] == {"id": "sivep_nlu_piloto_02", "texto": "Somente consultas descritivas."}


def test_metadados_nao_alteram_entrada(exemplo, politica):
    outro = exemplo.model_copy(deep=True)
    outro.motivo, outro.id, outro.familia_id = "SEGREDO", "OUTRO", "OUTRA"
    outro.evidencia_ids, outro.categoria = ["PROVENIENCIA_SECRETA"], "limites_escopo"
    outro.spans, outro.origens_contextuais = [], []
    outro.revisao.responsavel = "REVISOR_SECRETO"
    assert construir_entrada(outro, politica) == construir_entrada(exemplo, politica)
    outro.pergunta = "Outra pergunta"
    assert construir_entrada(outro, politica) != construir_entrada(exemplo, politica)
    outro.pergunta = exemplo.pergunta
    outro.contexto = ["histórico bruto"]
    assert construir_entrada(outro, politica) != construir_entrada(exemplo, politica)


def test_alvo_exclui_justificativa_e_proveniencia(exemplo):
    alvo = construir_alvo(exemplo).model_dump(mode="json")
    assert set(alvo) == {"decisao", "interpretacao", "alternativas", "lacunas", "esclarecimento", "razao_limitacao"}
    assert alvo["decisao"] == "executar"
    assert alvo["interpretacao"]["filtros"]["valor"] == "Mossoró"
    assert "JUSTIFICATIVA" not in json.dumps(alvo)


@pytest.mark.parametrize("decisao", ["executar", "clarificar", "fora_escopo", "nao_respondível"])
def test_generativo_reconstroi_decisao_e_consulta(exemplo, politica, decisao):
    payload = exemplo.model_dump()
    if decisao != "executar":
        payload.update(decisao=decisao, interpretacao=None)
        if decisao == "clarificar":
            payload.update(lacunas=["eixo_temporal"], esclarecimento="Qual data?")
        else:
            payload["razao_limitacao"] = "causalidade" if decisao == "fora_escopo" else "denominador_externo"
    ex = Exemplo.model_validate(payload)
    export = exportar_generativo(ex, politica)
    alvo = AlvoSemantico.model_validate_json(export["alvo_json"])
    assert alvo.decisao == decisao
    assert json.loads(export["alvo_json"]) == construir_alvo(ex).model_dump(mode="json")
    assert export["entrada"] == construir_entrada(ex, politica).model_dump(mode="json")


def test_invariantes_de_decisao_reutilizadas(exemplo):
    payload = construir_alvo(exemplo).model_dump()
    payload["decisao"] = "fora_escopo"
    payload["razao_limitacao"] = "causalidade"
    with pytest.raises(ValidationError):
        AlvoSemantico.model_validate(payload)
    payload.update(decisao="clarificar", interpretacao=None, razao_limitacao=None)
    with pytest.raises(ValidationError):
        AlvoSemantico.model_validate(payload)


def test_politica_fechada_e_nao_vazia():
    for payload in ({"id": "outra", "texto": "regras"}, {"id": "sivep_nlu_piloto_02", "texto": " "},
                    {"id": "sivep_nlu_piloto_02", "texto": "regras", "gabarito": {}}):
        with pytest.raises(ValidationError):
            Politica.model_validate(payload)


def test_componentes_reconstroem_logica_e_coortes(exemplo):
    from experiments.dataset_analitico.componentes import decompor, recompor
    payload = construir_alvo(exemplo).model_dump()
    payload["interpretacao"].update(
        metrica="proporcao", unidade="percentual", agrupamentos=["bairro_residencia"],
        ordenacao=[{"campo": "valor_metrica", "direcao": "asc"}], limite=3,
        filtros={"logica": "not", "itens": [{"logica": "and", "itens": [
            {"campo": "evolucao", "operador": "eq", "valor": "ignorado"},
            {"campo": "municipio_residencia", "operador": "eq", "valor": "Mossoró"}]}]},
        numerador={"filtros": {"campo": "evolucao", "operador": "eq", "valor": "obito"}},
        denominador={"filtros": {"campo": "evolucao", "operador": "in", "valor": ["cura", "obito"]}},
        tempo={"eixo": "data_notificacao", "inicio": "2024-01-01", "fim": "2024-02-29", "inicio_inclusivo": False},
    )
    alvo = AlvoSemantico.model_validate(payload)
    nos = decompor(alvo)
    assert {"caminho": ["decisao"], "tipo": "valor", "valor": "executar"} in [n.model_dump() for n in nos]
    result = recompor(list(reversed(nos)))
    assert result == alvo
    assert result.interpretacao.filtros.itens[0].itens[1].valor == "Mossoró"
    assert result.interpretacao.tempo.inicio_inclusivo is False
    assert result.interpretacao.denominador.filtros.valor == ["cura", "obito"]
    assert result.interpretacao.ordenacao[0].direcao == "asc"


def test_componentes_preservam_null_vazio_e_ordem():
    from experiments.dataset_analitico.componentes import decompor, recompor
    alvo = AlvoSemantico(decisao="clarificar", lacunas=["tempo", "territorio"], esclarecimento="Qual escopo?")
    result = recompor(decompor(alvo))
    assert result.interpretacao is None
    assert result.alternativas == []
    assert result.lacunas == ["tempo", "territorio"]


@pytest.mark.parametrize("nos", [
    [],
    [{"caminho": [], "tipo": "objeto"}, {"caminho": [], "tipo": "objeto"}],
    [{"caminho": [], "tipo": "objeto"}, {"caminho": ["x", "y"], "tipo": "valor", "valor": 1}],
    [{"caminho": [], "tipo": "lista"}, {"caminho": [2], "tipo": "valor", "valor": 1}],
    [{"caminho": [], "tipo": "objeto"}, {"caminho": [0], "tipo": "valor", "valor": 1}],
    [{"caminho": [], "tipo": "valor", "valor": {}}, {"caminho": ["x"], "tipo": "valor", "valor": 1}],
    [{"caminho": [], "tipo": "objeto"}, {"caminho": [True], "tipo": "valor", "valor": 1}],
    [{"caminho": [], "tipo": "objeto"}, {"caminho": [-1], "tipo": "valor", "valor": 1}],
])
def test_caminhos_invalidos_sao_recusados(nos):
    from experiments.dataset_analitico.componentes import NoComponente, recompor
    with pytest.raises(ValueError):
        recompor([NoComponente.model_validate(n) for n in nos])


def test_bio_parcial_sem_o_com_offsets_unicode(exemplo, politica):
    from experiments.dataset_analitico.bio import exportar_joint
    payload = exemplo.model_dump()
    payload.update(pergunta="Há COVID-19 em Mossoró? 🙂", spans=[
        {"inicio": 3, "fim": 11, "texto": "COVID-19", "campo": "classificacao_final"},
        {"inicio": 15, "fim": 22, "texto": "Mossoró", "campo": "municipio_residencia"},
    ])
    result = exportar_joint(Exemplo.model_validate(payload), politica)
    assert [t["texto"] for t in result["tokens"]] == ["Há", "COVID", "-", "19", "em", "Mossoró", "?", "🙂"]
    assert result["supervisao"]["bio"] == [None, "B-classificacao_final", "I-classificacao_final",
                                          "I-classificacao_final", None, "B-municipio_residencia", None, None]
    assert result["supervisao"]["mascara_bio"] == [False, True, True, True, False, True, False, False]
    assert result["tokens"][-1]["inicio"] == 24
    assert result["cobertura"]["spans_alinhados"] == 2
    assert result["cobertura"]["anotacao_completa"] is False
    assert result["cobertura"]["reconstroi_alvo"] is False


@pytest.mark.parametrize("spans,codigo", [
    ([{"inicio": 0, "fim": 6, "texto": "COVID-", "campo": "classificacao_final"},
      {"inicio": 5, "fim": 8, "texto": "-19", "campo": "metrica"}], "sobreposicao"),
    ([{"inicio": 0, "fim": 8, "texto": "COVID-19", "campo": "classificacao_final"}] * 2, "sobreposicao"),
    ([{"inicio": 0, "fim": 3, "texto": "COV", "campo": "classificacao_final"}], "limite_desalinhado"),
])
def test_bio_mascara_conflitos_inteiros(exemplo, politica, spans, codigo):
    from experiments.dataset_analitico.bio import exportar_joint
    payload = exemplo.model_dump()
    payload.update(pergunta="COVID-19", spans=spans)
    result = exportar_joint(Exemplo.model_validate(payload), politica)
    assert result["supervisao"]["bio"] == [None, None, None]
    assert result["supervisao"]["mascara_bio"] == [False, False, False]
    assert codigo in [p["codigo"] for p in result["cobertura"]["problemas"]]
    assert result["supervisao"]["decisao"] == "executar"


def test_bio_nao_inventa_spans_de_contexto(exemplo, politica):
    from experiments.dataset_analitico.bio import exportar_joint
    payload = exemplo.model_dump()
    payload.update(contexto=["Conte residentes em Mossoró."], pergunta="E as mulheres?", spans=[])
    result = exportar_joint(Exemplo.model_validate(payload), politica)
    assert all(v is None for v in result["supervisao"]["bio"])
    assert result["entrada"]["contexto"] == ["Conte residentes em Mossoró."]
    assert "sem_supervisao_contextual" in [p["codigo"] for p in result["cobertura"]["problemas"]]


BASE = Path("data/dataset_analitico/v0")


@pytest.fixture
def corpus_export(tmp_path):
    import shutil
    base = tmp_path / "corpus"
    base.mkdir()
    for nome in ("candidatos.jsonl", "familias.jsonl", "evidencias.jsonl", "fontes.json"):
        shutil.copyfile(BASE / nome, base / nome)
    shutil.copytree(BASE / "release", base / "release")
    return base


def politica_real():
    return Politica.model_validate_json((BASE / "politica_modelo.json").read_bytes())


@pytest.mark.parametrize("tipo", ["pergunta", "duplicata", "familia"])
def test_release_adulterada_recusada(corpus_export, tipo):
    from experiments.dataset_analitico.exportar_cli import preparar_pacote
    caminho = corpus_export / "release/treino.jsonl"
    linhas = caminho.read_text().splitlines()
    if tipo == "pergunta":
        row = json.loads(linhas[0])
        row["pergunta"] = "Pergunta adulterada"
        linhas[0] = json.dumps(row)
    elif tipo == "duplicata":
        linhas.append(linhas[0])
    else:
        caminho = corpus_export / "familias.jsonl"
        linhas = caminho.read_text().splitlines()
        row = json.loads(linhas[0])
        row["particao"] = "teste"
        linhas[0] = json.dumps(row)
    caminho.write_text("\n".join(linhas) + "\n")
    with pytest.raises(ValueError):
        preparar_pacote(corpus_export, politica_real())


def test_historico_nao_e_fonte(corpus_export):
    from experiments.dataset_analitico.exportar_cli import preparar_pacote
    antes = preparar_pacote(corpus_export, politica_real())
    (corpus_export / "release-54-historico").mkdir()
    (corpus_export / "release-54-historico/treino.jsonl").write_text("JSON inválido")
    assert preparar_pacote(corpus_export, politica_real()) == antes


def test_pacote_real_deterministico_roundtrip_hashes_e_entradas():
    import hashlib
    from experiments.dataset_analitico.componentes import NoComponente, recompor
    from experiments.dataset_analitico.exportar_cli import preparar_pacote
    arquivos = preparar_pacote(BASE, politica_real())
    assert arquivos == preparar_pacote(BASE, politica_real())
    manifesto = json.loads(arquivos["manifesto.json"])
    for nome, registro in manifesto["arquivos"].items():
        assert hashlib.sha256(arquivos[nome]).hexdigest() == registro["sha256"]
        assert len(arquivos[nome]) == registro["bytes"]
    assert "manifesto.json" not in manifesto["arquivos"]
    master = {r["id"]: Exemplo.model_validate(r) for r in (
        json.loads(linha) for linha in (BASE / "candidatos.jsonl").read_text().splitlines())}
    for parte, total in (("treino", 35), ("desenvolvimento", 13), ("teste", 12)):
        dados = {fmt: [json.loads(linha) for linha in arquivos[f"{fmt}/{parte}.jsonl"].splitlines()]
                 for fmt in ("joint", "generativo", "componentes")}
        assert all(len(rows) == total for rows in dados.values())
        for joint, gen, comp in zip(dados["joint"], dados["generativo"], dados["componentes"], strict=True):
            assert joint["id"] == gen["id"] == comp["id"]
            assert joint["entrada"] == gen["entrada"] == comp["entrada"]
            assert set(gen["entrada"]) == {"pergunta", "contexto", "politica"}
            esperado = construir_alvo(master[gen["id"]])
            assert AlvoSemantico.model_validate_json(gen["alvo_json"]) == esperado
            assert recompor([NoComponente.model_validate(n) for n in comp["nos"]]) == esperado
            assert len(joint["tokens"]) == len(joint["supervisao"]["bio"]) == len(joint["supervisao"]["mascara_bio"])
            assert not joint["cobertura"]["reconstroi_alvo"]


def test_hash_de_origem_reflete_bytes_e_politica(corpus_export):
    from experiments.dataset_analitico.exportar_cli import preparar_pacote
    a = preparar_pacote(corpus_export, politica_real())
    p = corpus_export / "fontes.json"
    p.write_text(p.read_text() + "\n")
    b = preparar_pacote(corpus_export, politica_real())
    assert a["generativo/treino.jsonl"] == b["generativo/treino.jsonl"]
    assert json.loads(a["manifesto.json"])["origens"] != json.loads(b["manifesto.json"])["origens"]
    raw = (BASE / "politica_modelo.json").read_bytes()
    c = preparar_pacote(corpus_export, politica_real(), politica_bytes=raw)
    assert json.loads(c["manifesto.json"])["politica_origem_sha256"] != json.loads(c["manifesto.json"])["politica_canonica_sha256"]
    with pytest.raises(ValueError):
        preparar_pacote(corpus_export, politica_real(), politica_bytes=b'{}')


def test_destino_existente_nao_e_modificado(tmp_path):
    from experiments.dataset_analitico.exportar_cli import gravar_pacote, preparar_pacote
    destino = tmp_path / "pacote"
    destino.mkdir()
    (destino / "sentinela").write_bytes(b"preservar")
    with pytest.raises(FileExistsError):
        gravar_pacote(preparar_pacote(BASE, politica_real()), destino)
    assert list(destino.iterdir()) == [destino / "sentinela"]
    assert (destino / "sentinela").read_bytes() == b"preservar"


def test_falha_io_nao_deixa_manifesto_de_sucesso(tmp_path, monkeypatch):
    from experiments.dataset_analitico.exportar_cli import gravar_pacote, preparar_pacote
    arquivos = preparar_pacote(BASE, politica_real())
    escrever = Path.write_bytes

    def falhar(self, conteudo):
        if self.name == "politica.json":
            raise OSError("IO interrompido")
        return escrever(self, conteudo)

    monkeypatch.setattr(Path, "write_bytes", falhar)
    destino = tmp_path / "incompleto"
    with pytest.raises(OSError, match="interrompido"):
        gravar_pacote(arquivos, destino)
    assert not (destino / "manifesto.json").exists()


def test_cli_exporta_e_recusa_erro_sem_criar_destino(tmp_path, corpus_export):
    import subprocess
    import sys
    destino = tmp_path / "saida"
    cmd = [sys.executable, "-m", "experiments.dataset_analitico.exportar_cli", str(corpus_export),
           "--politica", str(BASE / "politica_modelo.json"), "--saida", str(destino)]
    corrupto = corpus_export / "release/teste.jsonl"
    original = corrupto.read_bytes()
    corrupto.write_text("{}\n")
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode != 0
    assert not destino.exists()
    corrupto.write_bytes(original)
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (destino / "manifesto.json").is_file()
    assert subprocess.run(cmd, capture_output=True).returncode != 0
