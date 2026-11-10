import hashlib
import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from torch import nn
from transformers import PreTrainedTokenizerFast

from experiments.dataset_analitico.treino_debertinha import (
    ClassificadorBlocos,
    avaliar_decisoes,
    carregar_particao,
    criar_otimizador,
    executar_treinamento,
    pesos_balanceados,
    dividir_tokens,
    ajustar_modelo,
    tokenizar_blocos,
    treinar_epoca,
)


def test_blocos_preservam_todos_os_tokens_e_limite():
    tokens = list(range(11))
    blocos = dividir_tokens(tokens, limite=6, especiais=2)
    assert blocos == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10]]
    assert [t for bloco in blocos for t in bloco] == tokens


def test_rejeita_limites_invalidos_e_entrada_vazia():
    with pytest.raises(ValueError):
        dividir_tokens([1], limite=2, especiais=2)
    with pytest.raises(ValueError):
        dividir_tokens([], limite=6, especiais=2)


def test_classificador_agrega_blocos_por_exemplo_e_propagacao():
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(10, 2)

        def forward(self, input_ids, attention_mask):
            return (self.emb(input_ids),)

    torch.manual_seed(42)
    encoder = Encoder()
    model = ClassificadorBlocos(encoder, dimensao=2, classes=4)
    ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    saida = model(ids, mask)
    assert saida.shape == (1, 4)
    esperado = model.classificador(encoder.emb(ids)[:, 0, :].mean(dim=0, keepdim=True))
    torch.testing.assert_close(saida, esperado)
    saida.sum().backward()
    assert encoder.emb.weight.grad[1].abs().sum() > 0
    assert encoder.emb.weight.grad[3].abs().sum() > 0


def test_tokenizacao_preserva_conteudo_e_adiciona_especiais():
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3, "a": 4, "b": 5}
    base = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    base.pre_tokenizer = pre_tokenizers.Whitespace()
    base.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=base, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]"
    )
    dados = tokenizar_blocos("a b a b a", tokenizer, limite=6)
    assert dados["input_ids"].tolist() == [[1, 4, 5, 4, 5, 2], [1, 4, 2, 3, 3, 3]]
    assert dados["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]]


def test_treinar_epoca_atualiza_cabeca_e_encoder():
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(8, 2)

        def forward(self, input_ids, attention_mask):
            return (self.emb(input_ids),)

    torch.manual_seed(42)
    model = ClassificadorBlocos(Encoder(), dimensao=2, classes=4)
    anterior = model.encoder.emb.weight.detach().clone()
    otimizador = torch.optim.AdamW(model.parameters(), lr=0.01)
    exemplos = [({"input_ids": torch.tensor([[1, 2], [3, 4]]),
                  "attention_mask": torch.ones((2, 2), dtype=torch.long)}, 2)]
    perda = treinar_epoca(model, exemplos, otimizador, torch.device("cpu"))
    assert perda > 0
    assert not torch.equal(anterior, model.encoder.emb.weight)


def test_avaliacao_registra_confusao_e_loss_por_exemplo():
    class ModeloFixo(nn.Module):
        def forward(self, input_ids, attention_mask):
            return input_ids.float()

    exemplos = [
        ({"input_ids": torch.tensor([[0, 5, 0, 0]]), "attention_mask": torch.ones((1, 4))}, 0),
        ({"input_ids": torch.tensor([[0, 0, 5, 0]]), "attention_mask": torch.ones((1, 4))}, 2),
    ]
    resultado = avaliar_decisoes(ModeloFixo(), exemplos, torch.device("cpu"))
    assert resultado["total"] == 2
    assert resultado["acertos"] == 1
    assert resultado["matriz"][0][1] == 1
    assert resultado["matriz"][2][2] == 1
    assert resultado["loss"] > 0


def test_carregar_particao_exclui_alvo_do_texto_e_recusa_teste(tmp_path):
    linha = {"id": "x", "entrada": {"pergunta": "Quantos?", "contexto": [],
             "politica": {"id": "p", "texto": "regras"}},
             "alvo_json": json.dumps({"decisao": "executar", "segredo": "gabarito"})}
    (tmp_path / "treino.jsonl").write_text(json.dumps(linha) + "\n", encoding="utf-8")
    digest = hashlib.sha256((tmp_path / "treino.jsonl").read_bytes()).hexdigest()
    dados_enunciado = carregar_particao(tmp_path, "treino", modo="enunciado", sha256_esperado=digest)
    assert len(dados_enunciado) == 1
    assert dados_enunciado[0][0] == "x"
    assert dados_enunciado[0][1] == "Pergunta: Quantos?"
    assert "gabarito" not in dados_enunciado[0][1]
    assert dados_enunciado[0][2] == 0

    dados_integral = carregar_particao(tmp_path, "treino", modo="integral", sha256_esperado=digest)
    assert json.loads(dados_integral[0][1]) == linha["entrada"]
    assert "gabarito" not in dados_integral[0][1]

    with pytest.raises(ValueError):
        carregar_particao(tmp_path, "teste")


def test_carregar_particao_recusa_treino_sem_hash_confiavel(tmp_path):
    linha = {"id": "x", "entrada": {"pergunta": "Quantos?"},
             "alvo_json": json.dumps({"decisao": "executar"})}
    (tmp_path / "treino.jsonl").write_text(json.dumps(linha) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        carregar_particao(tmp_path, "treino")


def test_hash_confiavel_recusa_insercao_de_quarentena_no_treino(tmp_path):
    from pathlib import Path

    from experiments.dataset_analitico.contratos import Exemplo
    from experiments.dataset_analitico.exportacao import Politica, exportar_generativo

    base = Path("data/dataset_analitico/v1")
    original = (base / "exports/generativo/treino.jsonl").read_bytes()
    esperado = hashlib.sha256(original).hexdigest()
    candidato = next(json.loads(s) for s in (base / "release/quarentena.jsonl").read_text().splitlines()
                     if json.loads(s)["id"] == "exp1-014")
    politica = Politica.model_validate_json((base / "exports/politica.json").read_bytes())
    linha = json.dumps(exportar_generativo(Exemplo.model_validate(candidato), politica), ensure_ascii=False)
    (tmp_path / "treino.jsonl").write_bytes(original + linha.encode("utf-8") + b"\n")
    with pytest.raises(ValueError, match="SHA-256 divergente"):
        carregar_particao(tmp_path, "treino", sha256_esperado=esperado)
    (tmp_path / "treino.jsonl").write_bytes(original)
    assert len(carregar_particao(tmp_path, "treino", sha256_esperado=esperado)) == 107


def test_peso_de_classe_altera_gradiente_com_um_exemplo():
    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.zeros(1, 4))

        def forward(self, input_ids, attention_mask):
            return self.logits

    dados = [({"input_ids": torch.ones((1, 1)), "attention_mask": torch.ones((1, 1))}, 1)]
    modelos = [Modelo(), Modelo()]
    for modelo, pesos in zip(modelos, [None, [1.0, 3.0, 1.0, 1.0]], strict=True):
        opt = torch.optim.SGD(modelo.parameters(), lr=0.1)
        treinar_epoca(modelo, dados, opt, torch.device("cpu"), pesos=pesos)
    torch.testing.assert_close(modelos[1].logits, 3 * modelos[0].logits)


def test_pesos_sao_calculados_apenas_pelas_frequencias_de_treino():
    pesos = pesos_balanceados([0, 0, 1, 2, 3])
    assert pesos == pytest.approx([0.625, 1.25, 1.25, 1.25])
    with pytest.raises(ValueError):
        pesos_balanceados([0, 1])


def test_ajuste_salva_melhor_checkpoint_por_loss_de_desenvolvimento(tmp_path):
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(8, 2)

        def forward(self, input_ids, attention_mask):
            return (self.emb(input_ids),)

    torch.manual_seed(42)
    modelo = ClassificadorBlocos(Encoder(), dimensao=2, classes=4)
    dados = [({"input_ids": torch.tensor([[1, 2], [3, 4]]),
              "attention_mask": torch.ones((2, 2), dtype=torch.long)}, 2)]
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=0.01)
    relatorio = ajustar_modelo(modelo, dados, dados, otimizador, torch.device("cpu"), tmp_path, epocas=2)
    assert len(relatorio["epocas"]) == 2
    melhor = torch.load(tmp_path / "melhor.pt", weights_only=False)
    ultimo = torch.load(tmp_path / "ultimo.pt", weights_only=False)
    assert melhor["desenvolvimento"]["loss"] == min(e["desenvolvimento"]["loss"] for e in relatorio["epocas"])
    assert ultimo["epoca"] == 2
    assert "optimizer" in ultimo and "rng_cpu" in ultimo
    restaurado = ClassificadorBlocos(Encoder(), dimensao=2, classes=4)
    restaurado.load_state_dict(melhor["modelo"])
    assert avaliar_decisoes(restaurado, dados, torch.device("cpu"))["loss"] == pytest.approx(melhor["desenvolvimento"]["loss"])


def test_ajuste_registra_pesos_no_checkpoint(tmp_path):
    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.zeros(1, 4))

        def forward(self, input_ids, attention_mask):
            return self.logits

    modelo = Modelo()
    dados = [({"input_ids": torch.ones((1, 1)), "attention_mask": torch.ones((1, 1))}, 1)]
    opt = torch.optim.SGD(modelo.parameters(), lr=0.1)
    pesos = [1.0, 3.0, 1.0, 1.0]
    ajustar_modelo(modelo, dados, dados, opt, torch.device("cpu"), tmp_path, epocas=1, pesos=pesos)
    assert torch.load(tmp_path / "melhor.pt", weights_only=False)["pesos"] == pesos


def test_execucao_integra_leitura_tokenizacao_treino_e_relatorio(tmp_path):
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(8, 2)

        def forward(self, input_ids, attention_mask):
            return (self.emb(input_ids),)

    base = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3}, unk_token="[UNK]"))
    base.pre_tokenizer = pre_tokenizers.Whitespace()
    base.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=base, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]")
    entrada = {"id": "x", "entrada": {"pergunta": "Olá", "contexto": [], "politica": {}},
               "alvo_json": json.dumps({"decisao": "executar"})}
    for parte in ("treino", "desenvolvimento"):
        (tmp_path / f"{parte}.jsonl").write_text(json.dumps(entrada) + "\n", encoding="utf-8")
    modelo = ClassificadorBlocos(Encoder(), 2, 4)
    saida = tmp_path / "saida"
    digests = {p: hashlib.sha256((tmp_path / f"{p}.jsonl").read_bytes()).hexdigest()
               for p in ("treino", "desenvolvimento")}
    resultado = executar_treinamento(tmp_path, saida, tokenizer, modelo, torch.device("cpu"), epocas=1, limite=16,
                                    sha256_treino=digests["treino"], sha256_desenvolvimento=digests["desenvolvimento"])
    assert resultado["epocas"][0]["desenvolvimento"]["total"] == 1
    assert (saida / "melhor.pt").exists()
    assert json.loads((saida / "metricas.json").read_text())["epocas"] == resultado["epocas"]
    treino = [{**entrada, "id": str(i), "alvo_json": json.dumps({"decisao": classe})}
              for i, classe in enumerate(["executar", "executar", "clarificar", "fora_escopo", "nao_respondível"])]
    (tmp_path / "treino.jsonl").write_text("\n".join(map(json.dumps, treino)) + "\n", encoding="utf-8")
    resultado = executar_treinamento(tmp_path, tmp_path / "ponderado", tokenizer,
                                     ClassificadorBlocos(Encoder(), 2, 4), torch.device("cpu"),
                                     epocas=1, limite=16, balancear=True,
                                     sha256_treino=hashlib.sha256((tmp_path / "treino.jsonl").read_bytes()).hexdigest(),
                                     sha256_desenvolvimento=digests["desenvolvimento"])
    assert resultado["pesos"] == pytest.approx([0.625, 1.25, 1.25, 1.25])
    assert torch.load(tmp_path / "ponderado" / "melhor.pt", weights_only=False)["pesos"] == resultado["pesos"]


class ContadorOtimizador:
    def __init__(self):
        self.steps = 0
        self.zero_grads = 0
        self.param_groups = []

    def step(self):
        self.steps += 1

    def zero_grad(self, set_to_none=True):
        self.zero_grads += 1


def test_acumulacao_somente_avanca_a_cada_n_exemplos():
    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.zeros(1, 4))

        def forward(self, input_ids, attention_mask):
            return self.logits

    dados = [({"input_ids": torch.ones((1, 1)), "attention_mask": torch.ones((1, 1))}, i) for i in range(3)]
    resultados = {}
    for acumulacao in (1, 2):
        otimizador = ContadorOtimizador()
        treinar_epoca(Modelo(), list(dados), otimizador, torch.device("cpu"), acumulacao=acumulacao)
        resultados[acumulacao] = otimizador
    # 3 exemplos: com acumulacao 1 avança em todos (3 passos); com acumulacao 2,
    # avança no 2º exemplo e no resíduo final (2 passos), nunca no 1º e 3º isolados.
    assert resultados[1].steps == 3
    assert resultados[2].steps == 2
    assert resultados[2].zero_grads == 3  # zero inicial + um após cada passo


def test_acumulacao_normaliza_grupo_final_incompleto():
    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.zeros(1, 4))

        def forward(self, input_ids, attention_mask):
            return self.logits

    entrada = {"input_ids": torch.ones((1, 1)), "attention_mask": torch.ones((1, 1))}
    modelos = [Modelo(), Modelo()]
    for modelo, acumulacao in zip(modelos, (1, 8), strict=True):
        otimizador = torch.optim.SGD(modelo.parameters(), lr=0.1)
        treinar_epoca(modelo, [(entrada, 1)], otimizador, torch.device("cpu"), acumulacao=acumulacao)
    torch.testing.assert_close(modelos[0].logits, modelos[1].logits)


@pytest.mark.parametrize("pesos", [None, [0.6, 0.9, 2.1, 1.3]])
@pytest.mark.parametrize("tipo_otimizador", [torch.optim.SGD, torch.optim.AdamW], ids=["sgd", "adamw"])
def test_acumulacao_107_exemplos_residuo_tres_usa_media_do_grupo(pesos, tipo_otimizador):
    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.tensor([[0.1, -0.2, 0.3, -0.1]], dtype=torch.float64))

        def forward(self, input_ids, attention_mask):
            return self.logits

    entrada = {"input_ids": torch.ones((1, 1)), "attention_mask": torch.ones((1, 1))}
    dados = [(entrada, i % 4) for i in range(107)]
    atual, referencia, residuo_dividido_por_oito = Modelo(), Modelo(), Modelo()
    opt = tipo_otimizador(atual.parameters(), lr=0.1)
    treinar_epoca(atual, dados, opt, torch.device("cpu"), pesos=pesos, acumulacao=8)

    for modelo, divisor_errado in ((referencia, False), (residuo_dividido_por_oito, True)):
        otimizador = tipo_otimizador(modelo.parameters(), lr=0.1)
        for inicio in range(0, len(dados), 8):
            grupo = dados[inicio:inicio + 8]
            otimizador.zero_grad(set_to_none=True)
            perdas = []
            for x, rotulo in grupo:
                perda = nn.functional.cross_entropy(modelo(**x), torch.tensor([rotulo]))
                perdas.append(perda if pesos is None else perda * pesos[rotulo])
            divisor = 8 if divisor_errado else len(grupo)
            (torch.stack(perdas).sum() / divisor).backward()
            otimizador.step()

    torch.testing.assert_close(atual.logits, referencia.logits, rtol=1e-10, atol=1e-12)
    assert not torch.allclose(atual.logits, residuo_dividido_por_oito.logits)


def test_adamw_discriminativo_acumulacao_107_exemplos_residuo_tres():
    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(2, 3, dtype=torch.float64)
            self.classificador = nn.Linear(3, 4, dtype=torch.float64)

        def forward(self, input_ids, attention_mask):
            return self.classificador(torch.tanh(self.encoder(input_ids)))

    torch.manual_seed(42)
    atual = Modelo()
    referencia = Modelo()
    antigo = Modelo()
    referencia.load_state_dict(atual.state_dict())
    antigo.load_state_dict(atual.state_dict())
    atual_opt = criar_otimizador(atual, taxa=1e-4, lr_encoder=2e-5, lr_cabeca=5e-4)
    ref_opt = torch.optim.AdamW([
        {"params": referencia.encoder.parameters(), "lr": 2e-5},
        {"params": referencia.classificador.parameters(), "lr": 5e-4},
    ])
    antigo_opt = torch.optim.AdamW([
        {"params": antigo.encoder.parameters(), "lr": 2e-5},
        {"params": antigo.classificador.parameters(), "lr": 5e-4},
    ])
    pesos = [0.6, 0.9, 2.1, 1.3]
    dados = [({"input_ids": torch.tensor([[i / 107, (i % 7) / 7]], dtype=torch.float64),
               "attention_mask": torch.ones((1, 2))}, i % 4) for i in range(107)]
    treinar_epoca(atual, dados, atual_opt, torch.device("cpu"), pesos=pesos, acumulacao=8)

    for modelo, otimizador, divisor_antigo in ((referencia, ref_opt, False), (antigo, antigo_opt, True)):
        for inicio in range(0, len(dados), 8):
            grupo = dados[inicio:inicio + 8]
            otimizador.zero_grad(set_to_none=True)
            perdas = [nn.functional.cross_entropy(modelo(**entrada), torch.tensor([rotulo])) * pesos[rotulo]
                      for entrada, rotulo in grupo]
            (torch.stack(perdas).sum() / (8 if divisor_antigo else len(grupo))).backward()
            otimizador.step()

    assert [g["lr"] for g in atual_opt.param_groups] == [2e-5, 5e-4]
    for (nome, parametro), (nome_ref, parametro_ref) in zip(
        atual.named_parameters(), referencia.named_parameters(), strict=True,
    ):
        assert nome == nome_ref
        torch.testing.assert_close(parametro, parametro_ref, rtol=1e-10, atol=1e-12)
        for estado in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(atual_opt.state[parametro][estado], ref_opt.state[parametro_ref][estado])
        assert atual_opt.state[parametro]["step"].item() == 14
    assert not torch.allclose(atual_opt.state[atual.encoder.weight]["exp_avg"],
                              antigo_opt.state[antigo.encoder.weight]["exp_avg"])


def test_taxa_discriminativa_separa_grupos_de_parametros():
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(8, 2)

        def forward(self, input_ids, attention_mask):
            return (self.emb(input_ids),)

    modelo = ClassificadorBlocos(Encoder(), dimensao=2, classes=4)
    otimizador = criar_otimizador(modelo, taxa=0.001, lr_encoder=2e-5, lr_cabeca=5e-4)
    assert len(otimizador.param_groups) == 2
    grupos = {g["lr"]: g for g in otimizador.param_groups}
    assert set(grupos) == {2e-5, 5e-4}
    ids_encoder = {id(p) for p in modelo.encoder.parameters()}
    ids_cabeca = {id(p) for p in modelo.classificador.parameters()}
    assert {id(p) for p in grupos[2e-5]["params"]} == ids_encoder
    assert {id(p) for p in grupos[5e-4]["params"]} == ids_cabeca
    assert not (ids_encoder & ids_cabeca)

    # Sem taxas discriminativas, volta ao caminho de taxa única
    simples = criar_otimizador(modelo, taxa=0.001, lr_encoder=None, lr_cabeca=None)
    assert len(simples.param_groups) == 1
    assert simples.param_groups[0]["lr"] == 0.001
    assert len(simples.param_groups[0]["params"]) == len(ids_encoder | ids_cabeca)


@pytest.mark.parametrize("lr_encoder,lr_cabeca", [(2e-5, None), (None, 5e-4)])
def test_taxa_discriminativa_incompleta_e_rejeitada(lr_encoder, lr_cabeca):
    modelo = ClassificadorBlocos(nn.Linear(2, 2), dimensao=2, classes=4)
    with pytest.raises(ValueError, match="ambas"):
        criar_otimizador(modelo, taxa=0.001, lr_encoder=lr_encoder, lr_cabeca=lr_cabeca)


def test_taxa_discriminativa_exige_arquitetura_compativel():
    with pytest.raises(ValueError, match="encoder e classificador"):
        criar_otimizador(nn.Linear(2, 4), taxa=0.001, lr_encoder=2e-5, lr_cabeca=5e-4)
