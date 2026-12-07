import re

import pytest

from epidemai.nlu.contrato_nlu_unificado import EntradaNLU
from epidemai.nlu.tokens_nlu import preparar_entrada


class TokenizerFalso:
    is_fast = True
    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0

    def __call__(self, texto, *, add_special_tokens=False, return_offsets_mapping=False,
                 truncation=False):
        assert add_special_tokens is False and return_offsets_mapping is True
        assert truncation is False
        matches = list(re.finditer(r"\w+|[^\w\s]", texto, flags=re.UNICODE))
        return {
            "input_ids": [sum(ord(c) for c in m.group()) % 1000 + 10 for m in matches],
            "offset_mapping": [(m.start(), m.end()) for m in matches],
        }

    def num_special_tokens_to_add(self, pair=False):
        return 2


class TokenizerEspacoInicial(TokenizerFalso):
    """Reproduz offsets observados no DeBERTinha: token inclui espaço anterior."""

    def __call__(self, texto, **kwargs):
        resultado = super().__call__(texto, **kwargs)
        resultado["offset_mapping"] = [
            (inicio - 1 if inicio and texto[inicio - 1].isspace() else inicio, fim)
            for inicio, fim in resultado["offset_mapping"]
        ]
        return resultado


def test_espaco_do_subword_nao_amplia_offset_semantico():
    entrada = EntradaNLU(pergunta="Óbito em SP", historico=[])
    preparado = preparar_entrada(entrada, TokenizerEspacoInicial(), limite=16, orcamento_tokens=100)
    mapa = [item for bloco in preparado["mapa_tokens"] for item in bloco if item is not None]
    assert [(item["inicio"], item["fim"], item["texto"]) for item in mapa] == [
        (0, 5, "Óbito"), (6, 8, "em"), (9, 11, "SP")
    ]


def test_espacos_internos_e_tokens_somente_de_espaco_nao_sao_descartados():
    class TokenizerComEspaco(TokenizerFalso):
        def __call__(self, texto, **kwargs):
            return {"input_ids": [11, 12, 13], "offset_mapping": [(0, 2), (2, 3), (3, 4)]}

    entrada = EntradaNLU(pergunta="a  b", historico=[])
    preparado = preparar_entrada(entrada, TokenizerComEspaco(), limite=8, orcamento_tokens=100)
    mapa = [item for bloco in preparado["mapa_tokens"] for item in bloco if item is not None]
    assert [(item["inicio"], item["fim"], item["texto"]) for item in mapa] == [
        (0, 1, "a"), (2, 3, " "), (3, 4, "b")
    ]
    assert preparado["input_ids"][0, 1:4].tolist() == [11, 12, 13]


def test_offsets_preservados():
    entrada = EntradaNLU(
        pergunta="Óbito em SP",
        historico=["Casos de 2024"],
    )

    preparado = preparar_entrada(entrada, TokenizerFalso(), limite=16, orcamento_tokens=100)

    textos = {"pergunta": entrada.pergunta, "historico:0": entrada.historico[0]}
    vistos = []
    for bloco in preparado["mapa_tokens"]:
        for item in bloco:
            if item is not None:
                fonte = item["fonte"]
                assert textos[fonte][item["inicio"]:item["fim"]] == item["texto"]
                vistos.append(item)

    assert vistos[0]["fonte"] == "historico:0"
    assert vistos[-1]["fonte"] == "pergunta"
    assert any(item["texto"] == "Óbito" and item["inicio"] == 0 for item in vistos)
    assert any(item["texto"] == "Casos" and item["inicio"] == 0 for item in vistos)
    assert len({item["global"] for item in vistos}) == len(vistos)
    assert not preparado["excesso"]


def test_span_cruza_bloco():
    entrada = EntradaNLU(
        pergunta="um dois três quatro cinco seis sete oito",
        historico=[],
    )

    preparado = preparar_entrada(entrada, TokenizerFalso(), limite=8, orcamento_tokens=100)
    globais = preparado["ordem_global"].tolist()
    presentes = {valor for bloco in globais for valor in bloco if valor >= 0}

    assert presentes == set(range(8))
    assert len(preparado["input_ids"]) >= 2
    assert 4 in presentes and 7 in presentes


def test_excesso_sem_truncar():
    entrada = EntradaNLU(pergunta="um dois três quatro cinco seis sete oito", historico=[])

    preparado = preparar_entrada(entrada, TokenizerFalso(), limite=8, orcamento_tokens=5)
    globais = {valor for bloco in preparado["ordem_global"].tolist() for valor in bloco if valor >= 0}

    assert preparado["excesso"] is True
    assert globais == set(range(8))


@pytest.mark.parametrize("limite,orcamento", [(2, 100), (1, 100), (8, 0), (8, -1)])
def test_orcamento_invalido(limite, orcamento):
    with pytest.raises(ValueError):
        preparar_entrada(
            EntradaNLU(pergunta="um dois", historico=[]),
            TokenizerFalso(), limite=limite, orcamento_tokens=orcamento,
        )


def test_tokenizer_lento_falha_sem_aproximacao():
    tokenizer = TokenizerFalso()
    tokenizer.is_fast = False
    with pytest.raises(ValueError, match="fast"):
        preparar_entrada(EntradaNLU(pergunta="Óbito em SP", historico=[]), tokenizer,
                         limite=32, orcamento_tokens=100)


def test_preparar_entrada_aceita_bos_eos_sem_cls_sep():
    class TokenizerBosEos(TokenizerFalso):
        cls_token_id = None
        sep_token_id = None
        bos_token_id = 3
        eos_token_id = 4
        pad_token_id = 5

    preparado = preparar_entrada(
        EntradaNLU(pergunta="Óbito em SP", historico=["Casos"]),
        TokenizerBosEos(),
        limite=16,
        orcamento_tokens=100,
    )
    ids = preparado["input_ids"][0].tolist()
    assert ids[0] == 3
    assert 4 in ids
    assert ids.count(4) >= 2


def test_preparar_entrada_com_data_referencia_preserva_paridade_rust():
    from epidemai.nlu.runtime_numpy import preparar_entrada_rust

    class _RustTokFake:
        def encode(self, texto, add_special_tokens=False):
            assert add_special_tokens is False
            matches = list(re.finditer(r"\w+|[^\w\s]", texto, flags=re.UNICODE))
            return type(
                "_Enc",
                (),
                {
                    "ids": [sum(ord(c) for c in m.group()) % 1000 + 10 for m in matches],
                    "offsets": [(m.start(), m.end()) for m in matches],
                },
            )()

    entrada = EntradaNLU(pergunta="Óbito em 2026", historico=["Casos de 2025"])
    pt = preparar_entrada(
        entrada, TokenizerFalso(), limite=32, orcamento_tokens=100, data_referencia="2026-12-07"
    )
    rs = preparar_entrada_rust(
        entrada,
        _RustTokFake(),
        id_inicio=101,
        id_fim=102,
        id_pad=0,
        limite=32,
        orcamento_tokens=100,
        data_referencia="2026-12-07",
    )
    assert pt["input_ids"].numpy().tolist() == rs["input_ids"].tolist()
    assert pt["ordem_global"].numpy().tolist() == rs["ordem_global"].tolist()
    mapa_pt = [m for bloco in pt["mapa_tokens"] for m in bloco if m is not None]
    assert mapa_pt[0]["fonte"] == "data_referencia"
    assert any(m["fonte"] == "historico:0" for m in mapa_pt)
    assert mapa_pt[-1]["fonte"] == "pergunta"

    with pytest.raises(ValueError, match="data_referencia"):
        preparar_entrada(entrada, TokenizerFalso(), limite=32, orcamento_tokens=100, data_referencia="07/12/2026")
