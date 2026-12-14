import json

import httpx
import pytest
from pydantic import ValidationError

from epidemai.consultas.catalogo import (
    Catalogo,
    ConsultaExternaIndisponivel,
    executar,
    planejar,
)


def catalogo():
    return Catalogo.model_validate({"operacoes": [{
        "id": "livros", "descricao": "Contar livros",
        "recorte_publico": "Acervo municipal ativo; ano de aquisição.",
        "url": "https://exemplo.test/summary",
        "parametros": {"ano": {"tipo": "inteiro", "nome_http": "year",
                                "minimo": 2000, "maximo": 2030}},
        "fixos": {"formato": "total"}, "campo_resultado": "total",
        "rotulo": "Livros", "unidade": "livros", "fonte": "Biblioteca",
    }]})


class LLM:
    def __init__(self, resposta):
        self.resposta = resposta

    def chat(self, messages, max_tokens):
        assert max_tokens == 300
        assert "parametros" in messages[0]["content"]
        assert "nome_http" not in messages[0]["content"]
        return self.resposta


def test_mapping():
    def responder(request):
        assert dict(request.url.params) == {"year": "2020", "formato": "total"}
        return httpx.Response(200, json={"total": 7, "secreto": 90})
    with httpx.Client(transport=httpx.MockTransport(responder)) as client:
        result = executar(catalogo().operacoes[0], {"ano": 2020}, client=client)
    assert result == dict(operacao="livros", argumentos={"ano": 2020},
                          valor=7, rotulo="Livros", unidade="livros",
                          fonte="Biblioteca",
                          recorte_publico="Acervo municipal ativo; ano de aquisição.",
                          qualidade={})


@pytest.mark.parametrize("args", [{}, {"ano": True}, {"ano": "2020"},
                                  {"ano": 2020, "extra": 1}, {"ano": 1990}])
def test_argumentos_invalidos(args):
    with pytest.raises(ConsultaExternaIndisponivel, match="contract_invalid"):
        executar(catalogo().operacoes[0], args)


@pytest.mark.parametrize("body", [{"total": True}, {"total": -1},
                                  {"total": None}, {}, {"total": 1.0}])
def test_resultado_invalido(body):
    with httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=body))) as client:
        with pytest.raises(ConsultaExternaIndisponivel) as exc:
            executar(catalogo().operacoes[0], {"ano": 2020}, client=client)
    assert exc.value.codigo == "contract_invalid"


@pytest.mark.parametrize("status,body,code", [
    (401, {}, "denied"), (403, {}, "denied"),
    (302, {}, "unavailable"), (503, {"detail": {"code": "cache_degraded"}}, "cache_degraded"),
    (503, {"detail": {"code": "SQL secret"}}, "unavailable"),
])
def test_http_erros(status, body, code):
    with httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(status, json=body))) as client:
        with pytest.raises(ConsultaExternaIndisponivel) as exc:
            executar(catalogo().operacoes[0], {"ano": 2020}, client=client)
    assert exc.value.codigo == code


@pytest.mark.parametrize("content", [b"invalid", b"x" * (128 * 1024 + 1)])
def test_corpo_invalido(content):
    with httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=content))) as client:
        with pytest.raises(ConsultaExternaIndisponivel) as exc:
            executar(catalogo().operacoes[0], {"ano": 2020}, client=client)
    assert exc.value.codigo == "contract_invalid"


def test_timeout():
    def timeout(request):
        raise httpx.ReadTimeout("secret")
    with httpx.Client(transport=httpx.MockTransport(timeout)) as client:
        with pytest.raises(ConsultaExternaIndisponivel) as exc:
            executar(catalogo().operacoes[0], {"ano": 2020}, client=client)
    assert str(exc.value) == "timeout"


@pytest.mark.parametrize("fenced", [False, True])
def test_planejar(fenced):
    text = json.dumps(dict(acao="consultar", operacao="livros",
                           argumentos={"ano": 2020}, esclarecimento=None))
    if fenced:
        text = "```json\n" + text + "\n```"
    history = [{"role": "user", "content": "antes"}]
    assert planejar("quantos livros em 2020?", history, catalogo(), LLM(text)).acao == "consultar"
    assert history == [{"role": "user", "content": "antes"}]


@pytest.mark.parametrize("patch", [
    {"operacao": "inexistente"}, {"argumentos": {}},
    {"esclarecimento": "contradicao"}, {"acao": "documental"},
    {"extra": True}, {"argumentos": {"ano": True}},
])
def test_recusa_sem_fallback(patch):
    data = dict(acao="consultar", operacao="livros",
                argumentos={"ano": 2020}, esclarecimento=None)
    data.update(patch)
    assert planejar("?", [], catalogo(), LLM(json.dumps(data))).acao == "clarificar"


@pytest.mark.parametrize("text", ['prefix {"acao":"documental"}', "```JSON\n{}\n```",
                                  "{}", "[]", "null", "{}{}"])
def test_parser_fechado(text):
    assert planejar("?", [], catalogo(), LLM(text)).acao == "clarificar"


@pytest.mark.parametrize("pergunta", ["quantos?", "em 12023", "em 2023livros"])
def test_sem_inventar_ou_herdar(pergunta):
    resposta = json.dumps(dict(acao="consultar", operacao="livros",
                               argumentos={"ano": 2023}, esclarecimento=None))
    assert planejar(pergunta, [{"role": "user", "content": "2023"}],
                    catalogo(), LLM(resposta)).acao == "clarificar"


def test_esclarecimento_obrigatorio():
    resposta = '{"acao":"consultar","operacao":"livros","argumentos":{"ano":2023}}'
    assert planejar("2023", [], catalogo(), LLM(resposta)).acao == "clarificar"


def test_catalogo_fechado(tmp_path):
    data = catalogo().model_dump()
    data["operacoes"].append(data["operacoes"][0])
    with pytest.raises(ValidationError):
        Catalogo.model_validate(data)
    path = tmp_path / "catalogo.json"
    path.write_text(catalogo().model_dump_json())
    assert Catalogo.carregar(path) == catalogo()
    path.write_bytes(b" " * (256 * 1024 + 1))
    with pytest.raises(ValueError):
        Catalogo.carregar(path)


@pytest.mark.parametrize("patch", [
    {"url": "https://" + "user:secret" + "@" + "localhost/x"},
    {"url": "https://exemplo.test/x?q=1"},
    {"url": "https://exemplo.test/x#f"},
    {"url": "file:///etc/passwd"},
    {"campo_resultado": "a.b"}, {"script": "print(1)"},
    {"fixos": {"year": "2020"}},
    {"parametros": {"a": {"tipo": "inteiro", "nome_http": "x"},
                    "b": {"tipo": "texto", "nome_http": "x"}}},
])
def test_catalogo_rejeita_configuracao(patch):
    data = catalogo().model_dump()
    data["operacoes"][0].update(patch)
    with pytest.raises(ValidationError):
        Catalogo.model_validate(data)


@pytest.mark.parametrize("acao,esclarecimento", [
    ("documental", None), ("documental", "explicação"),
    ("clarificar", "Qual ano?"),
])
def test_acoes_sem_execucao(acao, esclarecimento):
    text = json.dumps(dict(acao=acao, operacao=None, argumentos={},
                           esclarecimento=esclarecimento))
    assert planejar("?", [], catalogo(), LLM(text)).acao == acao


@pytest.mark.parametrize("tipo,valor,pergunta,esperado", [
    ("booleano", True, "true", "consultar"),
    ("booleano", True, "sim", "clarificar"),
    ("texto", "ficção", "livros de ficção", "consultar"),
    ("texto", "ficção", "livros", "clarificar"),
    ("numero", 2.5, "valor 2.5", "consultar"),
    ("numero", 2.5, "valor 12.5", "clarificar"),
])
def test_capacidades_genericas(tipo, valor, pergunta, esperado):
    data = catalogo().model_dump()
    data["operacoes"][0]["parametros"] = {
        "filtro": {"tipo": tipo, "nome_http": "year"}}
    cat = Catalogo.model_validate(data)
    text = json.dumps(dict(acao="consultar", operacao="livros",
                           argumentos={"filtro": valor}, esclarecimento=None))
    assert planejar(pergunta, [], cat, LLM(text)).acao == esperado


@pytest.mark.parametrize("valor", [None, "", "  "])
def test_recorte_publico_obrigatorio(valor):
    data = catalogo().model_dump()
    if valor is None:
        data["operacoes"][0].pop("recorte_publico")
    else:
        data["operacoes"][0]["recorte_publico"] = valor
    with pytest.raises(ValidationError):
        Catalogo.model_validate(data)


@pytest.mark.parametrize("qualidade", [
    {"corte": "2026-01-01", "completude": False, "avisos": ["<b>Parcial</b>"]},
    {"corte": None, "completude": None, "avisos": None},
    {},
])
def test_qualidade_preservada(qualidade):
    data = catalogo().model_dump()
    data["operacoes"][0]["campos_qualidade"] = {
        "corte": "cut", "completude": "complete", "avisos": "warnings"}
    op = Catalogo.model_validate(data).operacoes[0]
    campos = {"corte": "cut", "completude": "complete", "avisos": "warnings"}
    body = {"total": 7, "segredo": 999}
    body.update({campos[k]: v for k, v in qualidade.items()})
    with httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=body)
    )) as client:
        result = executar(op, {"ano": 2020}, client=client)
    assert result["qualidade"] == qualidade
    assert "segredo" not in result


@pytest.mark.parametrize("key,value", [
    ("corte", 2026), ("completude", 1.5), ("completude", 1),
    ("avisos", "texto"), ("avisos", [1]), ("avisos", ["a"] * 21),
    ("corte", "x" * 2001),
])
def test_qualidade_invalida(key, value):
    data = catalogo().model_dump()
    data["operacoes"][0]["campos_qualidade"] = {key: "meta"}
    op = Catalogo.model_validate(data).operacoes[0]
    with httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"total": 7, "meta": value})
    )) as client:
        with pytest.raises(ConsultaExternaIndisponivel) as exc:
            executar(op, {"ano": 2020}, client=client)
    assert exc.value.codigo == "contract_invalid"


@pytest.mark.parametrize("mapping", [
    {"sql": "secret"}, {"corte": "a.b"}, {"corte": "total"},
    {"corte": "meta", "completude": "meta"},
])
def test_mapeamento_qualidade_fechado(mapping):
    data = catalogo().model_dump()
    data["operacoes"][0]["campos_qualidade"] = mapping
    with pytest.raises(ValidationError):
        Catalogo.model_validate(data)


def test_tipo_resultado_numero_aceita_decimal_e_rejeita_invalidos():
    data = catalogo().model_dump()
    data["operacoes"][0]["tipo_resultado"] = "numero"
    data["operacoes"][0]["campo_resultado"] = "death_rate"
    op = Catalogo.model_validate(data).operacoes[0]
    with httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"death_rate": 29.15})
    )) as client:
        res = executar(op, {"ano": 2020}, client=client)
    assert res["valor"] == 29.15

    for invalido in (True, -0.1, None, "29.15"):
        with httpx.Client(transport=httpx.MockTransport(
            lambda r, v=invalido: httpx.Response(200, json={"death_rate": v})
        )) as client:
            with pytest.raises(ConsultaExternaIndisponivel) as exc:
                executar(op, {"ano": 2020}, client=client)
        assert exc.value.codigo == "contract_invalid"


def test_parametros_opcionais_e_aliases_validacao():
    from pydantic import ValidationError
    from epidemai.consultas.catalogo import Parametro

    p_ok = Parametro(
        tipo="texto",
        nome_http="sintomas",
        obrigatorio=False,
        enum=["febre", "garganta"],
        aliases={"garganta": ["dor de garganta"]},
    )
    assert p_ok.obrigatorio is False

    with pytest.raises(ValidationError):
        Parametro(tipo="texto", nome_http="x", aliases={"a": ["b"]})

    with pytest.raises(ValidationError):
        Parametro(tipo="texto", nome_http="x", enum=["febre"], aliases={"inexistente": ["febre"]})

    data = catalogo().model_dump()
    data["operacoes"][0]["parametros"]["bairro"] = {
        "tipo": "texto",
        "nome_http": "bairros",
        "obrigatorio": False,
        "enum": ["CENTRO", "ABOLICOES"],
    }
    op = Catalogo.model_validate(data).operacoes[0]
    op.validar_argumentos({"ano": 2024})
    op.validar_argumentos({"ano": 2024, "bairro": "CENTRO"})
    with pytest.raises(ValueError):
        op.validar_argumentos({"bairro": "CENTRO"})
    with pytest.raises(ValueError):
        op.validar_argumentos({"ano": 2024, "desconhecido": "x"})
