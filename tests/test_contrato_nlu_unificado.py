import pytest
from pydantic import ValidationError

from experiments.dataset_analitico.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
    validar_anotacao,
)

PERGUNTA = "Óbito em SP e casos por mês"
HISTORICO = ["Recorte de 2024"]


def trecho(texto: str, inicio: int, fim: int, fonte: str = "pergunta") -> Trecho:
    return Trecho(fonte=fonte, inicio=inicio, fim=fim, texto=texto)


def componente(id_: str, texto: str, inicio: int, fim: int, *, decisao: str = "executar",
               depende_de: list[str] | None = None) -> ComponenteNLU:
    return ComponenteNLU(
        id=id_,
        trecho=trecho(texto, inicio, fim),
        decisao=decisao,
        depende_de=depende_de or [],
    )


def anotacao(componentes: list[ComponenteNLU], esclarecimento: str | None = None,
             *, pergunta: str = PERGUNTA, historico: list[str] | None = None) -> AnotacaoNLU:
    return AnotacaoNLU(
        versao="1.0.0",
        id="exemplo-1",
        familia_id="fam-1",
        entrada=EntradaNLU(pergunta=pergunta, historico=HISTORICO if historico is None else historico),
        componentes=componentes,
        esclarecimento=esclarecimento,
    )


def test_offsets_unicode():
    texto = "Óbito"
    a = anotacao([componente("c1", texto, 0, 5)], pergunta="Óbito em SP")

    assert validar_anotacao(a).componentes[0].trecho.texto == "Óbito"

    with pytest.raises(ValidationError):
        anotacao(
            [ComponenteNLU(id="c1", trecho=trecho("Obito", 0, 5), decisao="executar", depende_de=[])],
            pergunta="Óbito em SP",
        )


@pytest.mark.parametrize("caso", [
    "sobreposicao",
    "ids_duplicados",
    "dependencia_inexistente",
    "ciclo",
    "autodependencia",
    "aresta_duplicada",
])
def test_estrutura_invalida(caso):
    with pytest.raises(ValidationError):
        if caso == "sobreposicao":
            anotacao([componente("c1", "Óbito em", 0, 8), componente("c2", "em SP", 6, 11)])
        elif caso == "ids_duplicados":
            anotacao([componente("c1", "Óbito", 0, 5), componente("c1", "SP", 9, 11)])
        elif caso == "dependencia_inexistente":
            anotacao([componente("c1", "Óbito", 0, 5, depende_de=["x"])])
        elif caso == "ciclo":
            anotacao([
                componente("c1", "Óbito", 0, 5, depende_de=["c2"]),
                componente("c2", "SP", 9, 11, depende_de=["c1"]),
            ])
        elif caso == "autodependencia":
            anotacao([componente("c1", "Óbito", 0, 5, depende_de=["c1"])])
        else:
            anotacao([
                componente("c1", "Óbito", 0, 5, depende_de=["c2", "c2"]),
                componente("c2", "SP", 9, 11),
            ])


def test_componente_fora_da_pergunta_e_rejeitado():
    with pytest.raises(ValidationError):
        anotacao([componente("c1", "2024", 0, 4, depende_de=[])])
    with pytest.raises(ValidationError):
        anotacao([ComponenteNLU(
            id="c1", trecho=trecho("2024", 0, 4, fonte="historico:0"),
            decisao="executar", depende_de=[],
        )])


def test_esclarecimento_exclusivo():
    with pytest.raises(ValidationError):
        anotacao([componente("c1", "Óbito", 0, 5)], "Qual?")
    with pytest.raises(ValidationError):
        anotacao([], None)
    with pytest.raises(ValidationError):
        anotacao([], "   ")

    assert validar_anotacao(anotacao([], "Qual recorte?")).esclarecimento == "Qual recorte?"
    assert validar_anotacao(anotacao([componente("c1", "Óbito", 0, 5)])).componentes[0].id == "c1"


def test_dag_valido_e_dependencia_existente():
    a = anotacao([
        componente("c1", "Óbito", 0, 5, depende_de=["c2"]),
        componente("c2", "SP", 9, 11),
    ])

    validada = validar_anotacao(a)
    assert validada.componentes[0].depende_de == ["c2"]


def test_offsets_inteiros_nao_aceitam_booleano_ou_string():
    for inicio in (False, "0"):
        with pytest.raises(ValueError):
            Trecho(fonte="pergunta", inicio=inicio, fim=5, texto="Óbito")


def test_cadeia_profunda_valida_nao_depende_de_limite_de_recursao():
    n = 1100
    componentes = [componente(str(i), "x", 2 * i, 2 * i + 1,
                              depende_de=[str(i + 1)] if i < n - 1 else []) for i in range(n)]
    assert len(anotacao(componentes, pergunta=" ".join(["x"] * n), historico=[]).componentes) == n
