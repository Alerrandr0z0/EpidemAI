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
    dados_enunciado = carregar_particao(tmp_path, "treino", modo="enunciado")
    assert len(dados_enunciado) == 1
    assert dados_enunciado[0][0] == "x"
    assert dados_enunciado[0][1] == "Pergunta: Quantos?"
    assert "gabarito" not in dados_enunciado[0][1]
    assert dados_enunciado[0][2] == 0

    dados_integral = carregar_particao(tmp_path, "treino", modo="integral")
    assert json.loads(dados_integral[0][1]) == linha["entrada"]
    assert "gabarito" not in dados_integral[0][1]

    with pytest.raises(ValueError):
        carregar_particao(tmp_path, "teste")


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
    resultado = executar_treinamento(tmp_path, saida, tokenizer, modelo, torch.device("cpu"), epocas=1, limite=16)
    assert resultado["epocas"][0]["desenvolvimento"]["total"] == 1
    assert (saida / "melhor.pt").exists()
    assert json.loads((saida / "metricas.json").read_text())["epocas"] == resultado["epocas"]
    treino = [{**entrada, "id": str(i), "alvo_json": json.dumps({"decisao": classe})}
              for i, classe in enumerate(["executar", "executar", "clarificar", "fora_escopo", "nao_respondível"])]
    (tmp_path / "treino.jsonl").write_text("\n".join(map(json.dumps, treino)) + "\n", encoding="utf-8")
    resultado = executar_treinamento(tmp_path, tmp_path / "ponderado", tokenizer,
                                     ClassificadorBlocos(Encoder(), 2, 4), torch.device("cpu"),
                                     epocas=1, limite=16, balancear=True)
    assert resultado["pesos"] == pytest.approx([0.625, 1.25, 1.25, 1.25])
    assert torch.load(tmp_path / "ponderado" / "melhor.pt", weights_only=False)["pesos"] == resultado["pesos"]


class ContadorOtimizador:
    def __init__(self):
        self.steps = 0
        self.zero_grads = 0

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
