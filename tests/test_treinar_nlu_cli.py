import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.dataset_analitico.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
)
from experiments.dataset_analitico.treinar_nlu_cli import principal


def anotacao(id_: str = "exemplo-1", familia: str = "fam-1") -> AnotacaoNLU:
    return AnotacaoNLU(
        versao="1.0.0", id=id_, familia_id=familia,
        entrada=EntradaNLU(pergunta="Óbito em SP", historico=[]),
        componentes=[ComponenteNLU(
            id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=5, texto="Óbito"),
            decisao="executar", depende_de=[],
        )],
        esclarecimento=None,
    )


def escrever(caminho: Path, conteudo: str) -> str:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(conteudo, encoding="utf-8")
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def config_valida() -> dict:
    return {
        "modelo": "sagui-nlp/debertinha-ptbr-xsmall",
        "revisao": "f15ef7e1998ba249d1ec5e52a70a59903f984baa",
        "epocas": 1,
        "taxa": 0.0001,
        "acumulacao": 1,
        "limite": 32,
        "orcamento_tokens": 200,
        "semente": 42,
        "candidatos_limiares": [
            {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1},
        ],
    }


def preparar(tmp_path: Path, *, papel_treino: str = "treino", familia_dev: str = "fam-2"):
    base = tmp_path / "dados"
    base.mkdir(parents=True)
    sha_treino = escrever(base / "treino.jsonl", anotacao("e1", "fam-1").model_dump_json() + "\n")
    sha_dev = escrever(base / "dev.jsonl", anotacao("e2", familia_dev).model_dump_json() + "\n")

    manifesto_treino = {
        "versao": "1.0.0",
        "arquivos": [{
            "papel": papel_treino, "caminho": "treino.jsonl", "sha256": sha_treino,
            "ids": ["e1"], "familias": ["fam-1"],
        }],
    }
    manifesto_dev = {
        "versao": "1.0.0",
        "arquivos": [{
            "papel": "desenvolvimento", "caminho": "dev.jsonl", "sha256": sha_dev,
            "ids": ["e2"], "familias": [familia_dev],
        }],
    }
    caminho_manifesto_treino = base / "manifesto_treino.json"
    caminho_manifesto_dev = base / "manifesto_dev.json"
    caminho_manifesto_treino.write_text(json.dumps(manifesto_treino), encoding="utf-8")
    caminho_manifesto_dev.write_text(json.dumps(manifesto_dev), encoding="utf-8")

    config = base / "config.json"
    config.write_text(json.dumps(config_valida()), encoding="utf-8")

    return SimpleNamespace(
        base=base,
        manifesto_treino=caminho_manifesto_treino,
        manifesto_dev=caminho_manifesto_dev,
        sha256_manifesto_treino=hashlib.sha256(caminho_manifesto_treino.read_bytes()).hexdigest(),
        sha256_manifesto_dev=hashlib.sha256(caminho_manifesto_dev.read_bytes()).hexdigest(),
        config=config,
        saida=tmp_path / "saida",
        autorizacao_treino=None,
        preflight=True,
    )


def test_cli_preflight(tmp_path):
    chamadas = {"carregador": 0, "treinador": 0}

    def carregador(config):
        chamadas["carregador"] += 1
        return object()

    def treinador(resumo, carregador):
        chamadas["treinador"] += 1
        carregador(resumo["config"])
        return {"ok": True}

    args = preparar(tmp_path)
    resumo = principal(args, carregador=carregador, treinador=treinador)
    assert resumo["preflight"] is True
    assert chamadas == {"carregador": 0, "treinador": 0}

    args.preflight = False
    with pytest.raises(ValueError, match="autoriza"):
        principal(args, carregador=carregador, treinador=treinador)
    assert chamadas == {"carregador": 0, "treinador": 0}

    args.autorizacao_treino = "SIM"
    assert principal(args, carregador=carregador, treinador=treinador) == {"ok": True}
    assert chamadas == {"carregador": 1, "treinador": 1}


def test_cli_rejeita_hash_papel_e_familia_cruzada(tmp_path):
    chamadas = {"carregador": 0, "treinador": 0}

    def carregador(config):
        chamadas["carregador"] += 1
        return object()

    def treinador(resumo, carregador):
        chamadas["treinador"] += 1
        return {"ok": True}

    args = preparar(tmp_path)
    args.sha256_manifesto_treino = "0" * 64
    with pytest.raises(ValueError):
        principal(args, carregador=carregador, treinador=treinador)

    args = preparar(tmp_path / "papel", papel_treino="confirmatorio")
    with pytest.raises(ValueError):
        principal(args, carregador=carregador, treinador=treinador)

    args = preparar(tmp_path / "familia", familia_dev="fam-1")
    with pytest.raises(ValueError):
        principal(args, carregador=carregador, treinador=treinador)

    assert chamadas == {"carregador": 0, "treinador": 0}


def test_treino_integrado_cpu_seleciona_calibra_e_salva(tmp_path):
    import torch
    from test_modelo_nlu import EncoderFalso
    from test_tokens_nlu import TokenizerFalso

    args = preparar(tmp_path)
    args.preflight = False
    args.autorizacao_treino = "SIM"
    def carregador(config):
        encoder = EncoderFalso()
        encoder.config = SimpleNamespace(hidden_size=8)
        return TokenizerFalso(), encoder

    resultado = principal(args, carregador=carregador)
    assert resultado["melhor_epoca"] == 1
    assert resultado["limiares"] == config_valida()["candidatos_limiares"][0]
    checkpoint = torch.load(args.saida / "melhor.pt", map_location="cpu", weights_only=False)
    assert checkpoint["hashes"]["manifesto_treino"] == args.sha256_manifesto_treino
    assert checkpoint["versoes"]["torch"] == str(torch.__version__)
    assert "rng_cpu" in checkpoint and "otimizador" in checkpoint
    assert any(k.startswith("encoder.") for k in checkpoint["modelo"])
    assert checkpoint["limiares"] == resultado["limiares"]
    assert resultado["desenvolvimento"]["cadeia_exata"]["total"] == 1


def test_metadados_falsos_recusados_antes_de_carregar(tmp_path):
    args = preparar(tmp_path)
    # Conteúdo inclui família que não está no manifesto confiável apresentado.
    dados = args.base / "dev.jsonl"
    dados.write_text(anotacao("e2", "fam-1").model_dump_json() + "\n")
    m = json.loads(args.manifesto_dev.read_text())
    m["arquivos"][0]["sha256"] = hashlib.sha256(dados.read_bytes()).hexdigest()
    args.manifesto_dev.write_text(json.dumps(m))
    args.sha256_manifesto_dev = hashlib.sha256(args.manifesto_dev.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="metadados"):
        principal(args)


@pytest.mark.parametrize("taxa", [float("nan"), float("inf")])
def test_config_recusa_taxa_nao_finita(tmp_path, taxa):
    args = preparar(tmp_path)
    config = config_valida()
    config["taxa"] = taxa
    args.config.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        principal(args)


def test_selecao_restaura_epoca_com_menor_loss_dev(tmp_path, monkeypatch):
    import torch
    from test_modelo_nlu import EncoderFalso
    from test_tokens_nlu import TokenizerFalso
    from experiments.dataset_analitico import ciclo_nlu

    args = preparar(tmp_path)
    config = config_valida()
    config["epocas"] = 2
    args.config.write_text(json.dumps(config))
    args.preflight, args.autorizacao_treino = False, "SIM"
    estados = []

    def avaliar(modelo, exemplos, limiares):
        estados.append({k: v.detach().clone() for k, v in modelo.state_dict().items()})
        return {"loss": 0.1 if len(estados) == 1 else 0.9, "execucoes_indevidas": 0,
                "cadeia_exata": {"total": 1, "taxa": 0.}, "cobertura": 0.}

    monkeypatch.setattr(ciclo_nlu, "avaliar_desenvolvimento", avaliar)

    def carregar(config):
        encoder = EncoderFalso()
        encoder.config = SimpleNamespace(hidden_size=8)
        return TokenizerFalso(), encoder

    resultado = principal(args, carregador=carregar)
    assert resultado["melhor_epoca"] == 1
    checkpoint = torch.load(args.saida / "melhor.pt", weights_only=False)
    for k, v in estados[0].items():
        assert torch.equal(checkpoint["modelo"][k], v)
        assert torch.equal(estados[-1][k], v)  # calibra o melhor, não a última época


def test_saida_existente_nao_e_sobrescrita(tmp_path):
    args = preparar(tmp_path)
    args.saida.mkdir()
    artefato = args.saida / "meu_modelo.pt"
    artefato.write_bytes(b"usuario")
    with pytest.raises(ValueError, match="saída"):
        principal(args)
    assert artefato.read_bytes() == b"usuario"


def test_config_hash_e_valores_usam_mesmo_snapshot(tmp_path, monkeypatch):
    args = preparar(tmp_path)
    conteudo_original = args.config.read_bytes()
    ler_bytes, ler_texto = Path.read_bytes, Path.read_text
    modificado = config_valida()
    modificado["epocas"] = 99

    def bytes_mutantes(path):
        if path == args.config:
            conteudo = ler_bytes(path)
            path.write_text(json.dumps(modificado))
            return conteudo
        return ler_bytes(path)

    def texto_mutante(path, *a, **kw):
        conteudo = ler_texto(path, *a, **kw)
        if path == args.config:
            path.write_text(json.dumps(modificado))
        return conteudo

    monkeypatch.setattr(Path, "read_bytes", bytes_mutantes)
    monkeypatch.setattr(Path, "read_text", texto_mutante)
    resultado = principal(args)
    assert resultado["config"]["epocas"] == 1
    assert resultado["hashes"]["config"] == hashlib.sha256(conteudo_original).hexdigest()


def test_validar_config_aceita_hiperparametros_avancados_e_rejeita_invalidos():
    from experiments.dataset_analitico.treinar_nlu_cli import validar_config

    cfg = config_valida()
    cfg["taxa_cabecas"] = 0.0005
    cfg["weight_decay"] = 0.01
    cfg["jitter_spans"] = 0.2
    cfg["pesos_perda"] = {"bio": 1.0, "decisao": 2.0, "dependencia": 1.5}
    validar_config(cfg)

    invalidos = [
        {"taxa_cabecas": 0},
        {"taxa_cabecas": True},
        {"weight_decay": -0.01},
        {"jitter_spans": 1.0},
        {"jitter_spans": -0.1},
        {"pesos_perda": {}},
        {"pesos_perda": {"desconhecido": 1.0}},
        {"pesos_perda": {"bio": -1.0}},
        {"pesos_perda": {"bio": True}},
    ]
    for patch in invalidos:
        invalida = {**cfg, **patch}
        with pytest.raises(ValueError):
            validar_config(invalida)


def test_cli_emite_progresso_status_e_respeita_timeout(tmp_path, capsys, monkeypatch):
    from test_modelo_nlu import EncoderFalso
    from test_tokens_nlu import TokenizerFalso

    args = preparar(tmp_path / "run_ok")
    args.preflight = False
    args.autorizacao_treino = "SIM"
    args.heartbeat_segundos = 0.0

    def carregador(config):
        encoder = EncoderFalso()
        encoder.config = SimpleNamespace(hidden_size=8)
        return TokenizerFalso(), encoder

    resultado = principal(args, carregador=carregador)
    capturado = capsys.readouterr()
    assert "[nlu] inicio" in capturado.err
    assert "[nlu] epoca 1/1" in capturado.err
    assert "[nlu] concluido" in capturado.err
    status = json.loads((args.saida / "status.json").read_text(encoding="utf-8"))
    assert status["etapa"] == "concluido"
    assert status["melhor_epoca"] == resultado["melhor_epoca"]

    args_timeout = preparar(tmp_path / "run_timeout")
    args_timeout.preflight = False
    args_timeout.autorizacao_treino = "SIM"
    args_timeout.heartbeat_segundos = 0.0
    monkeypatch.setenv("NLU_TIMEOUT_SEGUNDOS", "0.000001")
    with pytest.raises(TimeoutError, match="tempo limite"):
        principal(args_timeout, carregador=carregador)


def test_cli_main_emite_stdout_compacto_e_preserva_metricas_completas(tmp_path, capsys, monkeypatch):
    import sys
    from experiments.dataset_analitico import treinar_nlu_cli
    from test_modelo_nlu import EncoderFalso
    from test_tokens_nlu import TokenizerFalso

    args = preparar(tmp_path / "run_cli")

    def carregador_falso(config):
        encoder = EncoderFalso()
        encoder.config = SimpleNamespace(hidden_size=8)
        return TokenizerFalso(), encoder

    monkeypatch.setattr(treinar_nlu_cli, "_carregar_modelo", carregador_falso)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "treinar_nlu_cli",
            "--base", str(args.base),
            "--manifesto-treino", str(args.manifesto_treino),
            "--manifesto-dev", str(args.manifesto_dev),
            "--sha256-manifesto-treino", args.sha256_manifesto_treino,
            "--sha256-manifesto-dev", args.sha256_manifesto_dev,
            "--config", str(args.config),
            "--saida", str(args.saida),
            "--autorizacao-treino", "SIM",
            "--heartbeat-segundos", "0",
        ],
    )
    treinar_nlu_cli.main()
    capturado = capsys.readouterr()
    stdout_json = json.loads(capturado.out)
    assert "historico" not in stdout_json
    assert stdout_json["melhor_epoca"] == 1
    assert stdout_json["epocas_executadas"] == 1
    assert Path(stdout_json["metricas_json"]).exists()
    metricas_completas = json.loads((args.saida / "metricas.json").read_text(encoding="utf-8"))
    assert len(metricas_completas["historico"]) == 1


def test_monitor_progresso_emite_heartbeat_e_stall(capsys):
    import time
    from experiments.dataset_analitico.treinar_nlu_cli import _MonitorProgresso

    monitor = _MonitorProgresso(heartbeat_segundos=0.02, stall_dump_segundos=0.03)
    monitor.iniciar()
    try:
        monitor.marcar("treino")
        time.sleep(0.08)
    finally:
        monitor.parar()
    capturado = capsys.readouterr()
    assert "[nlu][heartbeat] etapa=treino" in capturado.err
    assert "[nlu][stall]" in capturado.err
    assert monitor._thread is not None and not monitor._thread.is_alive()


def test_cli_retomar_permite_diretorio_existente_com_checkpoint(tmp_path):
    from test_modelo_nlu import EncoderFalso
    from test_tokens_nlu import TokenizerFalso

    args = preparar(tmp_path / "run_resume")
    args.preflight = False
    args.autorizacao_treino = "SIM"

    def carregador(config):
        encoder = EncoderFalso()
        encoder.config = SimpleNamespace(hidden_size=8)
        return TokenizerFalso(), encoder

    principal(args, carregador=carregador)
    args.retomar = True
    resumo_preflight = principal(SimpleNamespace(**{**vars(args), "preflight": True}), carregador=carregador)
    assert resumo_preflight["retomar"] is True
    res_ret = principal(args, carregador=carregador)
    assert res_ret["melhor_epoca"] == 1


def test_cli_aceita_tamanho_lote_e_amp_e_rejeita_valores_invalidos(tmp_path):
    from experiments.dataset_analitico.treinar_nlu_cli import validar_config
    from test_modelo_nlu import EncoderFalso
    from test_tokens_nlu import TokenizerFalso

    cfg = {**config_valida(), "tamanho_lote": 4, "amp": False}
    validar_config(cfg)
    for ruim in ({**cfg, "tamanho_lote": 0}, {**cfg, "tamanho_lote": True}, {**cfg, "amp": 1}):
        with pytest.raises(ValueError):
            validar_config(ruim)

    args = preparar(tmp_path / "run_lote")
    cfg_salva = json.loads(args.config.read_text(encoding="utf-8"))
    cfg_salva.update({"tamanho_lote": 2, "amp": True})
    args.config = tmp_path / "run_lote/config_lote.json"
    args.sha256_config = escrever(args.config, json.dumps(cfg_salva))
    args.preflight = False
    args.autorizacao_treino = "SIM"

    def carregador(config):
        encoder = EncoderFalso()
        encoder.config = SimpleNamespace(hidden_size=8)
        return TokenizerFalso(), encoder

    resumo = principal(args, carregador=carregador)
    assert resumo["melhor_epoca"] == 1


def test_config_v6_dropout_encoder_e_saneamento_nlu():
    import torch
    from experiments.dataset_analitico.pacote_kaggle_nlu import _CONFIG_OPCIONAL
    from experiments.dataset_analitico.saneamento_nlu import sanear_anotacao_v6
    from experiments.dataset_analitico.treinar_nlu_cli import _aplicar_dropout_encoder, validar_config

    novos_campos = {
        "cabecas_v6", "usar_crf", "label_smoothing_dependencia",
        "encoder_dropout", "paciencia_epocas", "absorver_spans_ponte", "fallback_por_componente",
    }
    assert novos_campos <= _CONFIG_OPCIONAL
    cfg = {
        **config_valida(),
        "cabecas_v6": True,
        "usar_crf": True,
        "label_smoothing_dependencia": 0.05,
        "encoder_dropout": 0.1,
        "paciencia_epocas": 4,
        "absorver_spans_ponte": True,
        "fallback_por_componente": True,
    }
    validar_config(cfg)
    for invalido in (
        {**cfg, "label_smoothing_dependencia": 1.0},
        {**cfg, "encoder_dropout": 0.8},
        {**cfg, "paciencia_epocas": 0},
        {**cfg, "usar_crf": "sim"},
    ):
        with pytest.raises(ValueError):
            validar_config(invalido)

    class ModDropout(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(attention_dropout=0.0, mlp_dropout=0.0, embedding_dropout=0.0)
            self.drop = torch.nn.Dropout(0.0)

    mod = ModDropout()
    _aplicar_dropout_encoder(mod, 0.15)
    assert mod.config.attention_dropout == 0.15
    assert mod.config.mlp_dropout == 0.15
    assert mod.drop.p == 0.15

    # Saneamento: Regra 1 inclui verbo de comando e Regra 2 remove ponte com vírgula
    pergunta = "Para auditoria, requisita-se os casos de dengue em Natal e, com base nisso, calcule a média."
    i_casos = pergunta.index("os casos")
    f_casos = pergunta.index(" e,")
    i_ponte = pergunta.index("com base")
    f_calc = pergunta.index(".")
    bruta = AnotacaoNLU(
        versao="1.0.0",
        id="san-1",
        familia_id="fam-san-1",
        entrada=EntradaNLU(pergunta=pergunta, historico=[]),
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=i_casos, fim=f_casos, texto=pergunta[i_casos:f_casos]),
                decisao="executar",
                depende_de=[],
            ),
            ComponenteNLU(
                id="c1",
                trecho=Trecho(fonte="pergunta", inicio=i_ponte, fim=f_calc, texto=pergunta[i_ponte:f_calc]),
                decisao="executar",
                depende_de=["c0"],
            ),
        ],
        esclarecimento=None,
    )
    saneada = sanear_anotacao_v6(bruta)
    assert saneada.componentes[0].trecho.texto == "requisita-se os casos de dengue em Natal"
    assert saneada.componentes[1].trecho.texto == "calcule a média"
    assert sanear_anotacao_v6(saneada) == saneada  # idempotente
