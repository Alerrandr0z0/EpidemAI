"""Testes de persistência local/Drive do executor da etapa 5."""

from pathlib import Path
import runpy

import pytest


RUNNER = Path("experiments/nlu_caminho_b/run_etapa5_colab.py")


def carregar_runner():
    return runpy.run_path(str(RUNNER.resolve()))


def test_copia_atomica_preserva_checkpoint_anterior_em_falha(tmp_path, monkeypatch):
    runner = carregar_runner()
    origem = tmp_path / "origem.pt"
    destino = tmp_path / "drive" / "ultimo.pt"
    origem.write_bytes(b"checkpoint novo")
    destino.parent.mkdir()
    destino.write_bytes(b"checkpoint anterior")

    def interromper(*args, **kwargs):
        raise OSError("falha simulada durante publicação")

    monkeypatch.setattr(runner["os"], "replace", interromper)
    with pytest.raises(OSError, match="falha simulada"):
        runner["_copiar_atomico"](origem, destino)

    assert destino.read_bytes() == b"checkpoint anterior"
    assert list(destino.parent.iterdir()) == [destino]


def test_preflight_bloqueia_treino_se_drive_nao_estiver_montado(tmp_path, monkeypatch):
    runner = carregar_runner()
    monkeypatch.setattr(runner["os"].path, "ismount", lambda _: False)

    with pytest.raises(RuntimeError, match="Drive não montado"):
        runner["_validar_drive"](tmp_path / "drive-mount", tmp_path / "drive-output")

    assert not (tmp_path / "drive-output").exists()


def test_espelhamento_publica_checkpoints_antes_do_status(tmp_path):
    runner = carregar_runner()
    origem = tmp_path / "saida"
    destino = tmp_path / "drive"
    origem.mkdir()
    (origem / "ultimo.pt").write_bytes(b"ultimo")
    (origem / "melhor.pt").write_bytes(b"melhor")
    (origem / "metricas.json").write_text('{"epoca": 1}\n', encoding="utf-8")
    (origem / "treino.log").write_bytes(b"treinamento em andamento\n")
    (origem / "status.json").write_text('{"epoca": 1}\n', encoding="utf-8")

    publicados = []
    copiar = runner["_copiar_atomico"]

    def registrar_copia(fonte, alvo):
        publicados.append(alvo.name)
        return copiar(fonte, alvo)

    runner["_espelhar_resultados"](origem, destino, copiar=registrar_copia)

    assert publicados[-1] == "status.json"
    assert publicados[:2] == ["ultimo.pt", "melhor.pt"]
    assert (destino / "ultimo.pt").read_bytes() == b"ultimo"
    assert (destino / "melhor.pt").read_bytes() == b"melhor"
    assert (destino / "treino.log").read_bytes() == b"treinamento em andamento\n"
    assert (destino / "status.json").read_text(encoding="utf-8") == '{"epoca": 1}\n'


def test_espelhamento_nao_publica_epoca_sem_checkpoint_completo(tmp_path):
    runner = carregar_runner()
    origem = tmp_path / "saida"
    destino = tmp_path / "drive"
    origem.mkdir()
    (origem / "ultimo.pt").write_bytes(b"ultimo")
    (origem / "status.json").write_text('{"epoca": 2}\n', encoding="utf-8")

    with pytest.raises(RuntimeError, match="checkpoints"):
        runner["_espelhar_resultados"](origem, destino)

    assert not (destino / "status.json").exists()


def test_espelhamento_bloqueia_checkpoint_por_symlink(tmp_path):
    runner = carregar_runner()
    origem = tmp_path / "saida"
    destino = tmp_path / "drive"
    origem.mkdir()
    (origem / "checkpoint-real.pt").write_bytes(b"ultimo")
    (origem / "ultimo.pt").symlink_to(origem / "checkpoint-real.pt")
    (origem / "melhor.pt").write_bytes(b"melhor")
    (origem / "status.json").write_text('{"epoca": 1}\n', encoding="utf-8")

    with pytest.raises(RuntimeError, match="checkpoints"):
        runner["_espelhar_resultados"](origem, destino)

    assert not (destino / "status.json").exists()


def test_retoma_checkpoints_do_drive_antes_de_usar_saida_local(tmp_path):
    runner = carregar_runner()
    drive = tmp_path / "drive"
    local = tmp_path / "saida"
    drive.mkdir()
    local.mkdir()
    (drive / "ultimo.pt").write_bytes(b"checkpoint drive epoch 4")
    (drive / "melhor.pt").write_bytes(b"melhor drive epoch 3")
    (drive / "status.json").write_text('{"epoca": 4}\n', encoding="utf-8")
    (local / "ultimo.pt").write_bytes(b"checkpoint efemero")

    runner["_restaurar_checkpoints"](drive, local)

    assert (local / "ultimo.pt").read_bytes() == b"checkpoint drive epoch 4"
    assert (local / "melhor.pt").read_bytes() == b"melhor drive epoch 3"
    assert (local / "status.json").read_text(encoding="utf-8") == '{"epoca": 4}\n'


def test_retoma_bloqueia_drive_com_estado_incompleto(tmp_path):
    runner = carregar_runner()
    drive = tmp_path / "drive"
    local = tmp_path / "saida"
    drive.mkdir()
    local.mkdir()
    (drive / "ultimo.pt").write_bytes(b"ultimo")
    (drive / "status.json").write_text('{"epoca": 4}\n', encoding="utf-8")

    with pytest.raises(RuntimeError, match="incompleto"):
        runner["_restaurar_checkpoints"](drive, local)

    assert not (local / "ultimo.pt").exists()


def test_executor_espelha_saida_antes_de_retornar(tmp_path, monkeypatch):
    runner = carregar_runner()
    origem = tmp_path / "saida"
    destino = tmp_path / "drive"
    origem.mkdir()
    (origem / "ultimo.pt").write_bytes(b"ultimo")
    (origem / "melhor.pt").write_bytes(b"melhor")
    (origem / "status.json").write_text('{"epoca": 1}\n', encoding="utf-8")

    class Processo:
        def poll(self):
            return 0

    monkeypatch.setattr(runner["subprocess"], "Popen", lambda *a, **kw: Processo())

    rc = runner["_executar_com_espelhamento"](
        ["treinar"], env={}, cwd=tmp_path, saida=origem, destino=destino, intervalo=0
    )

    assert rc == 0
    assert (destino / "ultimo.pt").read_bytes() == b"ultimo"
    assert (destino / "melhor.pt").read_bytes() == b"melhor"
    assert (destino / "status.json").exists()


def test_manifestos_separam_selecao_de_epoca_e_transferencia(tmp_path):
    runner = carregar_runner()
    nomes = (
        "manifesto_treino_cb.json",
        "manifesto_dev_epoca.json",
        "manifesto_dev_calibracao.json",
        "manifesto_dev_transferencia_b.json",
    )
    for nome in nomes:
        (tmp_path / nome).write_text("{}", encoding="utf-8")

    manifestos = runner["_resolver_manifestos_etapa5"](tmp_path)

    assert manifestos["treino"].name == "manifesto_treino_cb.json"
    assert manifestos["dev_epoca"].name == "manifesto_dev_epoca.json"
    assert manifestos["dev_calibracao"].name == "manifesto_dev_calibracao.json"
    assert manifestos["transferencia"].name == "manifesto_dev_transferencia_b.json"


def test_manifesto_transferencia_nao_substitui_dev_de_epoca(tmp_path):
    runner = carregar_runner()
    (tmp_path / "manifesto_treino_cb.json").write_text("{}", encoding="utf-8")
    (tmp_path / "manifesto_dev_transferencia_b.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError, match="dev_epoca"):
        runner["_resolver_manifestos_etapa5"](tmp_path)


def test_runner_etapa5_suporta_norberto_e_debertinha():
    runner = carregar_runner()

    assert tuple(runner["MODELOS"]) == ("norberto", "debertinha")
    c_nor = runner["_caminhos_braco"](Path("/l"), Path("/d"), "candidata", 42, modelo="norberto")
    c_deb = runner["_caminhos_braco"](Path("/l"), Path("/d"), "candidata", 42, modelo="debertinha")
    assert c_nor[0].name == "cb_candidata_s42"
    assert c_deb[0].name == "cb_debertinha_candidata_s42"
    assert c_nor[0] != c_deb[0] and c_nor[1] != c_deb[1]


def test_caminhos_do_par_isolam_controle_e_candidata(tmp_path):
    runner = carregar_runner()
    controle = runner["_caminhos_braco"](tmp_path / "local", tmp_path / "drive", "controle", 42)
    candidata = runner["_caminhos_braco"](tmp_path / "local", tmp_path / "drive", "candidata", 42)
    assert controle[0] != candidata[0]
    assert controle[1] != candidata[1]
    assert "controle" in controle[0].name and "candidata" in candidata[0].name
    with pytest.raises(ValueError):
        runner["_caminhos_braco"](tmp_path / "local", tmp_path / "drive", "../outro", 42)


def test_executor_inicia_com_saida_vazia_e_publica_log(tmp_path):
    import os
    import sys

    runner = carregar_runner()
    saida = tmp_path / "saida"
    destino = tmp_path / "drive"
    script = (
        "from pathlib import Path\n"
        f"p = Path({str(saida)!r})\n"
        "assert not p.exists() or not list(p.iterdir()), 'saida nao esta vazia'\n"
        "p.mkdir(exist_ok=True)\n"
        "(p / 'ultimo.pt').write_bytes(b'ultimo')\n"
        "(p / 'melhor.pt').write_bytes(b'melhor')\n"
        "(p / 'status.json').write_text('{\"epoca\": 1}')\n"
        "print('treino iniciou')\n"
    )
    rc = runner["_executar_com_espelhamento"](
        [sys.executable, "-c", script], env=dict(os.environ), cwd=tmp_path,
        saida=saida, destino=destino, intervalo=0.01,
    )
    assert rc == 0
    assert (destino / "ultimo.pt").read_bytes() == b"ultimo"
    assert "treino iniciou" in (destino / "treino.log").read_text()


def test_base_do_runner_resolve_dados_no_preflight_real(tmp_path):
    from experiments.dataset_analitico.treinar_nlu_cli import preflight
    from test_treinar_nlu_cli import preparar

    args = preparar(tmp_path)
    runner = carregar_runner()
    args.base = runner["_base_dados"]({
        "treino": args.manifesto_treino,
        "dev_epoca": args.manifesto_dev,
    })
    assert preflight(args)["preflight"] is True
    args.saida.mkdir()
    (args.saida / "ultimo.pt").write_bytes(b"checkpoint")
    args.retomar = True
    assert preflight(args)["retomar"] is True


def test_base_do_runner_recusa_manifestos_em_diretorios_distintos(tmp_path):
    runner = carregar_runner()
    with pytest.raises(ValueError, match="mesmo diretório"):
        runner["_base_dados"]({
            "treino": tmp_path / "treino" / "manifesto.json",
            "dev_epoca": tmp_path / "dev" / "manifesto.json",
        })


def test_validacao_de_transferencia_recusa_familia_compartilhada(tmp_path):
    import hashlib
    import json

    from test_treinar_nlu_cli import anotacao

    runner = carregar_runner()
    manifestos = {}
    for nome, papel in (("treino", "treino"), ("dev_epoca", "desenvolvimento"),
                        ("dev_calibracao", "desenvolvimento"),
                        ("transferencia", "desenvolvimento")):
        familia = "familia_treino" if nome in ("treino", "transferencia") else f"familia_{nome}"
        item = anotacao(f"id_{nome}", familia)
        caminho = tmp_path / ("dev_transferencia_b.jsonl" if nome == "transferencia" else f"{nome}.jsonl")
        caminho.write_text(item.model_dump_json() + "\n", encoding="utf-8")
        manifesto = tmp_path / f"{nome}.json"
        manifesto.write_text(json.dumps({"arquivos": [{
            "papel": papel, "caminho": caminho.name,
            "sha256": hashlib.sha256(caminho.read_bytes()).hexdigest(),
            "ids": [item.id], "familias": [item.familia_id],
        }]}), encoding="utf-8")
        manifestos[nome] = manifesto
    with pytest.raises(ValueError, match="família cruza"):
        runner["_validar_transferencia"](manifestos)
    item = anotacao("id_transferencia", "familia_transferencia")
    caminho = tmp_path / "dev_transferencia_b.jsonl"
    caminho.write_text(item.model_dump_json() + "\n", encoding="utf-8")
    manifesto = json.loads(manifestos["transferencia"].read_text())
    manifesto["arquivos"][0]["familias"] = [item.familia_id]
    manifesto["arquivos"][0]["sha256"] = hashlib.sha256(caminho.read_bytes()).hexdigest()
    manifestos["transferencia"].write_text(json.dumps(manifesto))
    assert runner["_validar_transferencia"](manifestos) == caminho
    caminho.write_text("dados alterados", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 divergente"):
        runner["_validar_transferencia"](manifestos)


def test_checkpoint_real_espelhado_permite_continuar_na_epoca_seguinte(tmp_path, monkeypatch):
    import torch

    from epidemai.nlu.modelo_nlu import ModeloNLU
    from experiments.dataset_analitico import ciclo_nlu
    from experiments.dataset_analitico.treino_nlu import montar_exemplo
    from test_contrato_nlu_unificado import anotacao, componente
    from test_modelo_nlu import EncoderFalso
    from test_tokens_nlu import TokenizerFalso

    runner = carregar_runner()
    ouro = anotacao(
        [componente("a", "Óbito", 0, 5, decisao="executar")],
        pergunta="Óbito em SP", historico=[],
    )
    exemplo = montar_exemplo(ouro, TokenizerFalso(), limite=32, orcamento_tokens=100)
    config = {
        "epocas": 2, "taxa": 0.001, "acumulacao": 1, "semente": 42,
        "candidatos_limiares": [
            {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1},
        ],
    }
    original = ciclo_nlu.treinar_epoca_nlu
    chamadas = []

    def interromper(*args, **kwargs):
        chamadas.append(1)
        if len(chamadas) == 2:
            raise TimeoutError("interrupção simulada")
        return original(*args, **kwargs)

    origem, drive, retomada = (tmp_path / nome for nome in ("origem", "drive", "retomada"))
    monkeypatch.setattr(ciclo_nlu, "treinar_epoca_nlu", interromper)
    with pytest.raises(TimeoutError, match="interrupção simulada"):
        ciclo_nlu.ajustar_nlu(
            ModeloNLU(EncoderFalso(dimensao=8), dimensao=8), [exemplo], [exemplo],
            config=config, saida=origem, hashes={"config": "h1"},
        )
    assert runner["_espelhar_resultados"](origem, drive)
    assert runner["_restaurar_checkpoints"](drive, retomada) == 1
    assert torch.load(retomada / "ultimo.pt", weights_only=False)["epoca"] == 1

    monkeypatch.setattr(ciclo_nlu, "treinar_epoca_nlu", original)
    with pytest.raises(ValueError, match="incompatível"):
        ciclo_nlu.ajustar_nlu(
            ModeloNLU(EncoderFalso(dimensao=8), dimensao=8), [exemplo], [exemplo],
            config=config, saida=retomada, hashes={"config": "outro"}, retomar=True,
        )
    resultado = ciclo_nlu.ajustar_nlu(
        ModeloNLU(EncoderFalso(dimensao=8), dimensao=8), [exemplo], [exemplo],
        config=config, saida=retomada, hashes={"config": "h1"}, retomar=True,
    )
    assert [item["epoca"] for item in resultado["historico"]] == [1, 2]
    assert torch.load(retomada / "ultimo.pt", weights_only=False)["epoca"] == 2


def test_exportar_fp16_remove_otimizador_e_rng_e_converte_pesos(tmp_path):
    import torch

    runner = carregar_runner()
    origem = tmp_path / "melhor.pt"
    destino = tmp_path / "melhor_fp16.pt"
    torch.save(
        {
            "epoca": 4,
            "modelo": {"w": torch.ones(2, 2, dtype=torch.float32), "idx": torch.tensor([1, 2])},
            "otimizador": {"state": {}},
            "scheduler": {"last_epoch": 4},
            "rng_cpu": torch.tensor([1]),
            "rng_python": (1,),
            "rng_cuda": [],
            "limiares": {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1},
            "config": {"modelo": "norberto"},
        },
        origem,
    )
    sha = runner["_exportar_fp16"](origem, destino)
    assert len(sha) == 64
    carregado = torch.load(destino, map_location="cpu", weights_only=False)
    for chave in ("otimizador", "scheduler", "rng_cpu", "rng_python", "rng_cuda"):
        assert chave not in carregado
    assert carregado["limiares"]["bio"] == 0.5
    assert carregado["config"]["modelo"] == "norberto"
    assert carregado["modelo"]["w"].dtype == torch.float16
    assert carregado["modelo"]["idx"].dtype == torch.int64


def test_runner_aceita_flag_sem_drive(tmp_path, monkeypatch):
    runner = carregar_runner()
    monkeypatch.setenv("EPIDEMAI_ETAPA5_DRIVE", str(tmp_path / "persist"))
    monkeypatch.setattr(runner["sys"], "argv", [
        "run_etapa5_colab.py", "--modelo", "norberto", "--seed", "42", "--braco", "candidata", "--sem-drive",
    ])
    # _validar_drive não deve ser chamado com --sem-drive; falha esperada só por ausência de arquivos após criar persist
    monkeypatch.setitem(runner, "_validar_drive", lambda *a, **kw: pytest.fail("não deve validar Drive"))
    with pytest.raises((RuntimeError, FileNotFoundError, PermissionError)):
        runner["main"]()
