"""Preflight de avaliação com fixtures, sem pesos nem reserva real."""

import hashlib
import json
from pathlib import Path

import pytest

from experiments.dataset_analitico.avaliar_nlu_cli import (
    avaliar_checkpoint_congelado,
    avaliar_fixtures_congelado,
    criar_preditor_checkpoint,
    main as cli_main,
    verificar_congelamento,
)
from test_contrato_nlu_unificado import anotacao, componente
from test_populacao_nlu import catalogo_exemplo


def sha(dados):
    return hashlib.sha256(dados).hexdigest()


def preparar(tmp_path):
    caminhos = {}
    for nome in ("checkpoint", "manifesto", "config", "tokenizer", "codigo"):
        caminho = tmp_path / f"{nome}.bin"
        caminho.write_bytes(f"fixture-{nome}".encode())
        caminhos[nome] = caminho
    limiares = {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1}
    lb = json.dumps(limiares, sort_keys=True, separators=(",", ":")).encode()
    protocolo = {"versao": "1.0.0", "hashes": {nome: sha(path.read_bytes()) for nome, path in caminhos.items()},
                 "limiares": limiares, "sha256_limiares": sha(lb)}
    arquivo = tmp_path / "protocolo.json"
    arquivo.write_text(json.dumps(protocolo), encoding="utf-8")
    return caminhos, arquivo, sha(arquivo.read_bytes())


def test_preflight_congela_snapshots_sem_carregar_pesos(tmp_path):
    caminhos, protocolo, esperado = preparar(tmp_path)
    resultado = verificar_congelamento(caminhos, protocolo, sha256_protocolo=esperado)
    assert resultado["hashes"]["checkpoint"] == sha(b"fixture-checkpoint")
    assert resultado["_snapshots"]["checkpoint"] == b"fixture-checkpoint"
    assert resultado["_snapshots"]["manifesto"] == b"fixture-manifesto"
    caminhos["checkpoint"].write_bytes(b"alteracao-posterior")
    assert resultado["_snapshots"]["checkpoint"] == b"fixture-checkpoint"


@pytest.mark.parametrize("nome", ["checkpoint", "config", "tokenizer", "codigo"])
def test_hash_divergente_aborta_antes_de_abrir_manifesto(tmp_path, monkeypatch, nome):
    caminhos, protocolo, esperado = preparar(tmp_path)
    caminhos[nome].write_bytes(b"adulterado")
    leitura_original = Path.read_bytes

    def protegida(path):
        assert path != caminhos["manifesto"], "abriu manifesto antes de validar o congelamento"
        return leitura_original(path)

    monkeypatch.setattr(Path, "read_bytes", protegida)
    with pytest.raises(ValueError, match="divergente"):
        verificar_congelamento(caminhos, protocolo, sha256_protocolo=esperado)


def test_protocolo_e_limiares_alterados_abortam_antes_dos_artefatos(tmp_path, monkeypatch):
    caminhos, protocolo, esperado = preparar(tmp_path)
    conteudo = json.loads(protocolo.read_text())
    conteudo["limiares"]["bio"] = 0.9
    protocolo.write_text(json.dumps(conteudo))
    original = Path.read_bytes

    def protegida(path):
        assert path not in caminhos.values(), "abriu artefato antes de verificar protocolo e limiares"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", protegida)
    with pytest.raises(ValueError, match="protocolo"):
        verificar_congelamento(caminhos, protocolo, sha256_protocolo=esperado)
    novo_hash = sha(protocolo.read_bytes())
    with pytest.raises(ValueError, match="limiares"):
        verificar_congelamento(caminhos, protocolo, sha256_protocolo=novo_hash)


def test_manifesto_adulterado_e_symlink_sao_recusados(tmp_path):
    caminhos, protocolo, esperado = preparar(tmp_path)
    caminhos["manifesto"].write_bytes(b"outro")
    with pytest.raises(ValueError, match="manifesto divergente"):
        verificar_congelamento(caminhos, protocolo, sha256_protocolo=esperado)
    caminhos["manifesto"].write_bytes(b"fixture-manifesto")
    link = tmp_path / "tokenizer-link"
    link.symlink_to(caminhos["tokenizer"])
    caminhos["tokenizer"] = link
    with pytest.raises(ValueError, match="não regular"):
        verificar_congelamento(caminhos, protocolo, sha256_protocolo=esperado)


def preparar_amostra_fixture(tmp_path):
    caminhos, protocolo, _ = preparar(tmp_path)
    ouro = anotacao([componente("a", "Óbito", 0, 5)])
    dados = (ouro.model_dump_json() + "\n").encode()
    (tmp_path / "avaliacao.jsonl").write_bytes(dados)
    manifesto = {"versao": "1.0.0", "arquivos": [{"papel": "confirmatorio",
        "caminho": "avaliacao.jsonl", "sha256": sha(dados), "ids": [ouro.id],
        "familias": [ouro.familia_id]}]}
    caminhos["manifesto"].write_text(json.dumps(manifesto), encoding="utf-8")
    obj = json.loads(protocolo.read_text())
    obj["hashes"]["manifesto"] = sha(caminhos["manifesto"].read_bytes())
    protocolo.write_text(json.dumps(obj), encoding="utf-8")
    return caminhos, protocolo, sha(protocolo.read_bytes()), ouro


def test_avaliador_usa_snapshots_e_nao_fornece_gabarito(tmp_path):
    caminhos, protocolo, esperado, ouro = preparar_amostra_fixture(tmp_path)
    chamadas = []

    def prever(entrada, modelo, limiares):
        assert entrada == ouro.entrada
        assert set(modelo) == {"checkpoint", "config", "tokenizer", "codigo"}
        assert modelo["checkpoint"] == b"fixture-checkpoint"
        assert limiares["bio"] == 0.5
        caminhos["checkpoint"].write_bytes(b"mudou depois da captura")
        assert modelo["checkpoint"] == b"fixture-checkpoint"
        chamadas.append(1)
        return anotacao([componente("x", "Óbito", 0, 5)])

    resultado = avaliar_fixtures_congelado(tmp_path, caminhos, protocolo,
                                           sha256_protocolo=esperado, prever=prever)
    assert chamadas == [1]
    assert resultado["avaliacao"]["primario"]["classes"]["executar"]["acertos"] == 1
    assert resultado["avaliacao"]["secundario"]["cadeia_exata"]["total"] == 1


def test_avaliador_mantem_falha_de_inferencia_no_denominador(tmp_path):
    caminhos, protocolo, esperado, _ = preparar_amostra_fixture(tmp_path)

    def falhar(entrada, modelo, limiares):
        raise RuntimeError("falha de fixture")

    resultado = avaliar_fixtures_congelado(tmp_path, caminhos, protocolo,
                                           sha256_protocolo=esperado, prever=falhar)
    assert resultado["avaliacao"]["falhas_tecnicas"] == 1
    assert resultado["avaliacao"]["primario"]["classes"]["executar"]["total"] == 1
    assert resultado["avaliacao"]["primario"]["classes"]["executar"]["acertos"] == 0


def test_avaliador_nao_abre_amostra_se_checkpoint_divergir(tmp_path, monkeypatch):
    caminhos, protocolo, esperado, _ = preparar_amostra_fixture(tmp_path)
    caminhos["checkpoint"].write_bytes(b"adulterado")
    original = Path.read_bytes

    def guardado(path):
        assert path.name != "avaliacao.jsonl", "amostra aberta antes do congelamento"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guardado)
    with pytest.raises(ValueError, match="checkpoint divergente"):
        avaliar_fixtures_congelado(tmp_path, caminhos, protocolo,
                                   sha256_protocolo=esperado, prever=lambda *args: None)


def test_avaliador_recusa_metadados_divergentes_antes_da_inferencia(tmp_path):
    caminhos, protocolo, _, _ = preparar_amostra_fixture(tmp_path)
    manifesto = json.loads(caminhos["manifesto"].read_text())
    manifesto["arquivos"][0]["familias"] = ["familia-falsa"]
    caminhos["manifesto"].write_text(json.dumps(manifesto), encoding="utf-8")
    obj = json.loads(protocolo.read_text())
    obj["hashes"]["manifesto"] = sha(caminhos["manifesto"].read_bytes())
    protocolo.write_text(json.dumps(obj), encoding="utf-8")
    chamado = []
    with pytest.raises(ValueError, match="metadados"):
        avaliar_fixtures_congelado(tmp_path, caminhos, protocolo,
                                   sha256_protocolo=sha(protocolo.read_bytes()),
                                   prever=lambda *args: chamado.append(True))
    assert chamado == []


def test_avaliador_conta_predicao_de_outra_entrada_como_falha(tmp_path):
    caminhos, protocolo, esperado, _ = preparar_amostra_fixture(tmp_path)

    def prever_outra(entrada, modelo, limiares):
        return anotacao([], "Qual?", pergunta="Outra pergunta")

    resultado = avaliar_fixtures_congelado(tmp_path, caminhos, protocolo,
                                           sha256_protocolo=esperado, prever=prever_outra)
    assert resultado["avaliacao"]["falhas_tecnicas"] == 1
    assert resultado["avaliacao"]["primario"]["classes"]["executar"]["total"] == 1


def test_avaliador_recusa_familia_primaria_duplicada_antes_da_inferencia(tmp_path):
    caminhos, protocolo, _, ouro = preparar_amostra_fixture(tmp_path)
    segundo = ouro.model_copy(update={"id": "segundo"})
    dados = (ouro.model_dump_json() + "\n" + segundo.model_dump_json() + "\n").encode()
    (tmp_path / "avaliacao.jsonl").write_bytes(dados)
    manifesto = json.loads(caminhos["manifesto"].read_text())
    manifesto["arquivos"][0]["ids"] = [ouro.id, segundo.id]
    manifesto["arquivos"][0]["sha256"] = sha(dados)
    caminhos["manifesto"].write_text(json.dumps(manifesto))
    obj = json.loads(protocolo.read_text())
    obj["hashes"]["manifesto"] = sha(caminhos["manifesto"].read_bytes())
    protocolo.write_text(json.dumps(obj))
    chamadas = []
    with pytest.raises(ValueError, match="família"):
        avaliar_fixtures_congelado(tmp_path, caminhos, protocolo,
                                   sha256_protocolo=sha(protocolo.read_bytes()),
                                   prever=lambda *args: chamadas.append(True))
    assert not chamadas


def preparar_completo(tmp_path, *, amostra=False):
    if amostra:
        caminhos, protocolo, _, _ = preparar_amostra_fixture(tmp_path)
    else:
        caminhos, protocolo, _ = preparar(tmp_path)
    obj = json.loads(protocolo.read_text())
    obj["versao"] = "1.1.0"
    for nome in ("modelo_config", "tokenizer_config", "special_tokens_map"):
        caminho = tmp_path / f"{nome}.json"
        caminho.write_bytes(f"fixture-{nome}".encode())
        caminhos[nome] = caminho
        obj["hashes"][nome] = sha(caminho.read_bytes())
    protocolo.write_text(json.dumps(obj))
    return caminhos, protocolo, sha(protocolo.read_bytes())


def test_snapshot_completo_inclui_configuracoes_do_tokenizer(tmp_path):
    caminhos, protocolo, esperado = preparar_completo(tmp_path)
    resultado = verificar_congelamento(caminhos, protocolo, sha256_protocolo=esperado)
    assert resultado["versao_protocolo"] == "1.1.0"
    for nome in ("modelo_config", "tokenizer_config", "special_tokens_map"):
        assert resultado["_snapshots"][nome] == f"fixture-{nome}".encode()


@pytest.mark.parametrize("nome", ["modelo_config", "tokenizer_config", "special_tokens_map"])
def test_arquivo_tokenizer_completo_alterado_aborta_antes_do_manifesto(tmp_path, monkeypatch, nome):
    caminhos, protocolo, esperado = preparar_completo(tmp_path)
    caminhos[nome].write_bytes(b"alterado")
    original = Path.read_bytes

    def guardado(path):
        assert path != caminhos["manifesto"]
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guardado)
    with pytest.raises(ValueError, match="divergente"):
        verificar_congelamento(caminhos, protocolo, sha256_protocolo=esperado)


def test_preditor_fixture_recebe_todos_os_snapshots_tokenizer(tmp_path):
    caminhos, protocolo, esperado = preparar_completo(tmp_path, amostra=True)
    recebidos = []

    def prever(entrada, modelo, limiares):
        recebidos.append(set(modelo))
        return anotacao([componente("x", "Óbito", 0, 5)])

    resultado = avaliar_fixtures_congelado(tmp_path, caminhos, protocolo, sha256_protocolo=esperado, prever=prever)
    assert {"modelo_config", "tokenizer_config", "special_tokens_map"} <= recebidos[0]
    assert resultado["tokenizer_snapshot_completo"] is True


def test_formato_antigo_nao_alega_snapshot_completo(tmp_path):
    caminhos, protocolo, esperado, _ = preparar_amostra_fixture(tmp_path)
    resultado = avaliar_fixtures_congelado(tmp_path, caminhos, protocolo, sha256_protocolo=esperado,
                                           prever=lambda *args: anotacao([componente("x", "Óbito", 0, 5)]))
    assert resultado["tokenizer_snapshot_completo"] is False


def preparar_amostra_estratificada(tmp_path):
    from experiments.dataset_analitico.populacao_nlu import dimensionar_avaliacao, sortear_familias

    caminhos, protocolo, _ = preparar_completo(tmp_path)
    catalogo = catalogo_exemplo()
    plano = dimensionar_avaliacao(catalogo)
    familias = sortear_familias(catalogo, plano, semente=42)
    ouro = [anotacao([componente("c", "Óbito", 0, 5, decisao=f["decisao_indice"])])
            .model_copy(update={"id": f"pedido-{i}", "familia_id": f["chave_semantica"]})
            for i, f in enumerate(familias)]
    dados = "".join(a.model_dump_json() + "\n" for a in ouro).encode()
    (tmp_path / "amostra.jsonl").write_bytes(dados)
    manifesto = {"versao": "1.0.0", "arquivos": [{"papel": "confirmatorio",
        "caminho": "amostra.jsonl", "sha256": sha(dados), "ids": [a.id for a in ouro],
        "familias": [a.familia_id for a in ouro]}]}
    caminhos["manifesto"].write_text(json.dumps(manifesto))
    caminhos["catalogo"] = tmp_path / "catalogo.json"
    caminhos["catalogo"].write_text(json.dumps(catalogo, ensure_ascii=False))
    obj = json.loads(protocolo.read_text())
    obj["versao"] = "1.2.0"
    obj["hashes"]["catalogo"] = sha(caminhos["catalogo"].read_bytes())
    obj["hashes"]["manifesto"] = sha(caminhos["manifesto"].read_bytes())
    obj["desenho_amostral"] = {"plano": plano, "semente": 42, "ids_secundarios": []}
    protocolo.write_text(json.dumps(obj, ensure_ascii=False))
    return caminhos, protocolo, sha(protocolo.read_bytes()), ouro


def test_amostra_estratificada_validada_sem_expor_catalogo_ao_preditor(tmp_path):
    caminhos, protocolo, esperado, ouro = preparar_amostra_estratificada(tmp_path)
    chamadas = []

    def prever(entrada, modelo, limiares):
        assert "catalogo" not in modelo and "manifesto" not in modelo
        chamadas.append(1)
        return anotacao([componente("x", "Óbito", 0, 5)])

    resultado = avaliar_fixtures_congelado(tmp_path, caminhos, protocolo,
                                           sha256_protocolo=esperado, prever=prever)
    assert len(chamadas) == len(ouro) == 16
    assert resultado["finito"]["decisoes"]["executar"]["total"] == 4
    assert resultado["finito"]["decisoes"]["executar"]["acertos"] == 4


def test_amostra_incompleta_aborta_antes_de_qualquer_predicao(tmp_path):
    caminhos, protocolo, _, ouro = preparar_amostra_estratificada(tmp_path)
    dados = "".join(a.model_dump_json() + "\n" for a in ouro[:-1]).encode()
    (tmp_path / "amostra.jsonl").write_bytes(dados)
    manifesto = json.loads(caminhos["manifesto"].read_text())
    manifesto["arquivos"][0].update(sha256=sha(dados), ids=[a.id for a in ouro[:-1]],
                                    familias=[a.familia_id for a in ouro[:-1]])
    caminhos["manifesto"].write_text(json.dumps(manifesto))
    obj = json.loads(protocolo.read_text())
    obj["hashes"]["manifesto"] = sha(caminhos["manifesto"].read_bytes())
    protocolo.write_text(json.dumps(obj))
    chamadas = []
    with pytest.raises(ValueError, match="amostra"):
        avaliar_fixtures_congelado(tmp_path, caminhos, protocolo,
                                   sha256_protocolo=sha(protocolo.read_bytes()),
                                   prever=lambda *args: chamadas.append(True))
    assert chamadas == []


def test_classe_diferente_do_catalogo_aborta_antes_de_qualquer_predicao(tmp_path):
    caminhos, protocolo, _, _ = preparar_amostra_estratificada(tmp_path)
    caminho = tmp_path / "amostra.jsonl"
    linhas = [json.loads(linha) for linha in caminho.read_text().splitlines()]
    linhas[0]["componentes"][0]["decisao"] = "clarificar"
    dados = "".join(json.dumps(linha, ensure_ascii=False) + "\n" for linha in linhas).encode()
    caminho.write_bytes(dados)
    manifesto = json.loads(caminhos["manifesto"].read_text())
    manifesto["arquivos"][0]["sha256"] = sha(dados)
    caminhos["manifesto"].write_text(json.dumps(manifesto))
    obj = json.loads(protocolo.read_text())
    obj["hashes"]["manifesto"] = sha(caminhos["manifesto"].read_bytes())
    protocolo.write_text(json.dumps(obj))
    chamadas = []
    with pytest.raises(ValueError, match="amostra"):
        avaliar_fixtures_congelado(tmp_path, caminhos, protocolo,
                                   sha256_protocolo=sha(protocolo.read_bytes()),
                                   prever=lambda *args: chamadas.append(True))
    assert chamadas == []


def _preparar_checkpoint_real_sintetico(tmp_path: Path):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from transformers import DebertaV2Config, DebertaV2Model, PreTrainedTokenizerFast

    from epidemai.nlu.contrato_nlu_unificado import EntradaNLU, decisoes_para_versao
    from epidemai.nlu.modelo_nlu import ModeloNLU
    from experiments.dataset_analitico.populacao_nlu import dimensionar_avaliacao, sortear_familias

    modelo_dir = tmp_path / "modelo_src"
    modelo_dir.mkdir()
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3, "Óbito": 4, "em": 5, "2022": 6}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]", pad_token="[PAD]"
    )
    fast_tok.save_pretrained(modelo_dir)
    if not (modelo_dir / "special_tokens_map.json").exists():
        (modelo_dir / "special_tokens_map.json").write_text(
            json.dumps({"cls_token": "[CLS]", "sep_token": "[SEP]", "pad_token": "[PAD]", "unk_token": "[UNK]"}),
            encoding="utf-8",
        )

    cfg = DebertaV2Config(
        vocab_size=len(vocab),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
    )
    cfg.save_pretrained(modelo_dir)
    limiares = {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1}
    config_treino = {
        "modelo": "sintetico/debertinha",
        "revisao": "rev-1",
        "versao_contrato": "2.0.0",
        "classes_decisao": list(decisoes_para_versao("2.0.0")),
        "epocas": 3,
        "taxa": 1e-4,
        "acumulacao": 1,
        "limite": 64,
        "orcamento_tokens": 128,
        "semente": 42,
        "candidatos_limiares": [limiares],
    }
    modelo = ModeloNLU(DebertaV2Model(cfg), dimensao=8)
    ckpt_path = tmp_path / "melhor.pt"
    torch.save({"epoca": 3, "modelo": modelo.state_dict(), "config": config_treino}, ckpt_path)
    config_path = tmp_path / "config_treino.json"
    config_path.write_text(json.dumps(config_treino), encoding="utf-8")
    codigo_path = tmp_path / "inferencia_nlu.py"
    codigo_path.write_text("# codigo congelado\n", encoding="utf-8")

    catalogo = catalogo_exemplo()
    plano = dimensionar_avaliacao(catalogo)
    familias = sortear_familias(catalogo, plano, semente=42)
    ouro = [
        anotacao([componente("c", "Óbito", 0, 5, decisao=f["decisao_indice"])])
        .model_copy(update={"id": f"pedido-{i}", "familia_id": f["chave_semantica"],
                            "entrada": EntradaNLU(pergunta="Óbito em 2022", historico=[])})
        for i, f in enumerate(familias)
    ]
    dados = "".join(a.model_dump_json() + "\n" for a in ouro).encode()
    (tmp_path / "amostra.jsonl").write_bytes(dados)
    manifesto = {
        "versao": "1.0.0",
        "arquivos": [
            {
                "papel": "confirmatorio",
                "caminho": "amostra.jsonl",
                "sha256": sha(dados),
                "ids": [a.id for a in ouro],
                "familias": [a.familia_id for a in ouro],
            }
        ],
    }
    manifesto_path = tmp_path / "manifesto.json"
    manifesto_path.write_text(json.dumps(manifesto), encoding="utf-8")
    catalogo_path = tmp_path / "catalogo.json"
    catalogo_path.write_text(json.dumps(catalogo, ensure_ascii=False), encoding="utf-8")

    caminhos = {
        "config": config_path,
        "tokenizer": modelo_dir / "tokenizer.json",
        "tokenizer_config": modelo_dir / "tokenizer_config.json",
        "special_tokens_map": modelo_dir / "special_tokens_map.json",
        "modelo_config": modelo_dir / "config.json",
        "codigo": codigo_path,
        "catalogo": catalogo_path,
        "checkpoint": ckpt_path,
        "manifesto": manifesto_path,
    }
    lb = json.dumps(limiares, sort_keys=True, separators=(",", ":")).encode()
    protocolo_obj = {
        "versao": "1.2.0",
        "hashes": {k: sha(p.read_bytes()) for k, p in caminhos.items()},
        "limiares": limiares,
        "sha256_limiares": sha(lb),
        "desenho_amostral": {"plano": plano, "semente": 42, "ids_secundarios": []},
    }
    protocolo_path = tmp_path / "protocolo.json"
    protocolo_path.write_text(json.dumps(protocolo_obj, ensure_ascii=False), encoding="utf-8")
    return caminhos, protocolo_path, sha(protocolo_path.read_bytes()), ouro


def test_criar_preditor_checkpoint_executa_offline_em_duas_ou_tres_assinaturas(tmp_path):
    caminhos, protocolo_path, sha_prot, ouro = _preparar_checkpoint_real_sintetico(tmp_path)
    verificado = verificar_congelamento(caminhos, protocolo_path, sha256_protocolo=sha_prot)
    prever = criar_preditor_checkpoint(verificado["_snapshots"])
    pred2 = prever(ouro[0].entrada, verificado["_limiares"])
    pred3 = prever(ouro[0].entrada, {"ignorado": b""}, verificado["_limiares"])
    assert pred2.entrada == ouro[0].entrada
    assert pred3.entrada == ouro[0].entrada


def test_avaliar_checkpoint_congelado_e_cli_main_geram_resultado_auditavel(tmp_path):
    caminhos, protocolo_path, sha_prot, _ = _preparar_checkpoint_real_sintetico(tmp_path)
    resultado = avaliar_checkpoint_congelado(tmp_path, caminhos, protocolo_path, sha256_protocolo=sha_prot)
    assert resultado["modo_avaliacao"] == "checkpoint_congelado_offline"
    assert resultado["melhor_epoca_checkpoint"] == 3
    assert resultado["tokenizer_snapshot_completo"] is True
    assert resultado["falhas"] == []
    assert resultado["avaliacao"]["falhas_tecnicas"] == 0
    assert resultado["finito"]["decisoes"]["executar"]["total"] == 4

    mapa_path = tmp_path / "arquivos.json"
    mapa_path.write_text(json.dumps({k: str(v) for k, v in caminhos.items()}), encoding="utf-8")
    saida_path = tmp_path / "sub" / "resultado.json"
    cli_main([
        "--base", str(tmp_path),
        "--protocolo", str(protocolo_path),
        "--sha256-protocolo", sha_prot,
        "--arquivos", str(mapa_path),
        "--saida", str(saida_path),
    ])
    salvo = json.loads(saida_path.read_text(encoding="utf-8"))
    assert salvo["sha256_protocolo"] == sha_prot
    assert salvo["melhor_epoca_checkpoint"] == 3


def test_protocolo_v130_valida_politica_seletiva_telemetria_e_estratos(tmp_path):
    caminhos, protocolo_path, _, _ = _preparar_checkpoint_real_sintetico(tmp_path)
    obj = json.loads(protocolo_path.read_text(encoding="utf-8"))
    politica = {"limiar_confianca": 0.7, "max_componentes_aceitos": 3, "acao_fallback": "clarificar"}
    pb = json.dumps(politica, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    obj["versao"] = "1.3.0"
    obj["politica_seletiva"] = politica
    obj["sha256_politica_seletiva"] = sha(pb)
    protocolo_path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    sha_v13 = sha(protocolo_path.read_bytes())

    resultado = avaliar_checkpoint_congelado(tmp_path, caminhos, protocolo_path, sha256_protocolo=sha_v13)
    assert resultado["versao_protocolo"] == "1.3.0"
    assert resultado["telemetria_execucao"]["total_pedidos"] == 16
    assert resultado["telemetria_execucao"]["latencia_ms_p50"] >= 0.0
    assert resultado["telemetria_execucao"]["latencia_ms_p95"] >= resultado["telemetria_execucao"]["latencia_ms_p50"]
    assert resultado["seletivo_e_estratos"]["seletivo"]["politica"] == politica
    assert "global" in resultado["seletivo_e_estratos"]

    # Adulterar política após congelamento deve abortar
    obj_adulterado = json.loads(protocolo_path.read_text(encoding="utf-8"))
    obj_adulterado["politica_seletiva"]["limiar_confianca"] = 0.1
    prot_ruim = tmp_path / "prot_ruim.json"
    prot_ruim.write_text(json.dumps(obj_adulterado, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="política seletiva divergente"):
        verificar_congelamento(caminhos, prot_ruim, sha256_protocolo=sha(prot_ruim.read_bytes()))
