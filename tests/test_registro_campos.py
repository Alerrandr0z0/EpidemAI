"""
Testes unitários para RegistroCampos e catálogo nuclear tipado do SIVEP-Gripe.
"""
import pytest
from pydantic import ValidationError

from epidemai.registro_campos import (
    DefinicaoCampo,
    RegistroCampos,
    obter_registro_campos,
)


def test_registro_campos_nucleares_presentes():
    registro = obter_registro_campos()
    campos_essenciais = [
        "CS_SEXO",
        "NU_IDADE_N",
        "TP_IDADE",
        "BAIRRO_REF",
        "ZONA",
        "DT_SIN_PRI",
        "DT_NOTIFIC",
        "CLASSI_FIN",
        "UTI",
        "HOSPITAL",
        "SUPORT_VEN",
        "EVOLUCAO",
    ]
    for c in campos_essenciais:
        assert c in registro.campos, f"Campo essencial '{c}' ausente do registro"
        def_c = registro.obter(c)
        assert isinstance(def_c, DefinicaoCampo)
        assert def_c.campo == c
        assert def_c.rotulo != ""


def test_registro_campos_valida_valores_codificados():
    registro = obter_registro_campos()
    sexo = registro.obter("CS_SEXO")
    assert "M" in sexo.valores
    assert "F" in sexo.valores

    evolucao = registro.obter("EVOLUCAO")
    assert "2" in evolucao.valores  # Óbito
    assert evolucao.valores["2"].lower().startswith("obito")


def test_registro_campos_imutabilidade():
    registro = obter_registro_campos()
    with pytest.raises(TypeError):
        registro.campos["NOVO_CAMPO"] = DefinicaoCampo(
            campo="NOVO_CAMPO", rotulo="Novo", tipo="categorico"
        )


def test_registro_campos_obter_com_case_insensitive_e_inexistente():
    registro = obter_registro_campos()
    assert registro.obter("cs_sexo").campo == "CS_SEXO"
    assert registro.obter("CS_SEXO").campo == "CS_SEXO"

    with pytest.raises(KeyError):
        registro.obter("CAMPO_INEXISTENTE_XYZ")


def test_registro_campos_validar_campo():
    registro = obter_registro_campos()
    assert registro.validar_campo("CS_SEXO") is True
    assert registro.validar_campo("cs_sexo") is True
    assert registro.validar_campo("CLASSI_FIN") is True
    assert registro.validar_campo("CAMPO_TOTALMENTE_INVALIDO") is False


def test_registro_campos_campos_por_tipo():
    registro = obter_registro_campos()
    campos_cod = registro.campos_por_tipo("codificado")
    nomes_cod = [c.campo for c in campos_cod]
    assert "CS_SEXO" in nomes_cod
    assert "CLASSI_FIN" in nomes_cod
    assert "EVOLUCAO" in nomes_cod
    assert "UTI" in nomes_cod
    assert "HOSPITAL" in nomes_cod

    campos_data = registro.campos_por_tipo("data")
    nomes_data = [c.campo for c in campos_data]
    assert "DT_SIN_PRI" in nomes_data
    assert "DT_NOTIFIC" in nomes_data

    campos_num = registro.campos_por_tipo("numerico")
    nomes_num = [c.campo for c in campos_num]
    assert "NU_IDADE_N" in nomes_num

    campos_cat = registro.campos_por_tipo("categorico")
    nomes_cat = [c.campo for c in campos_cat]
    assert "BAIRRO_REF" in nomes_cat


def test_registro_campos_bairro_ref_territorio():
    registro = obter_registro_campos()
    bairro = registro.obter("BAIRRO_REF")
    assert bairro.tipo == "categorico"
    assert bairro.dimensao is True
    assert len(bairro.valores) >= 49
    assert "AREA RURAL DE MOSSORO" in bairro.valores
    assert "NAO INFORMADO" in bairro.valores
    assert "SANTO ANTONIO" in bairro.valores
    assert "NAO INFORMADO" in bairro.ignorados
    assert "AREA RURAL DE MOSSORO" in bairro.validos


def test_registro_campos_protocolo_mapping():
    registro = obter_registro_campos()
    assert "CS_SEXO" in registro
    assert "CAMPO_INVALIDO" not in registro
    assert len(registro) >= 12
    item = registro["EVOLUCAO"]
    assert isinstance(item, DefinicaoCampo)
    assert item.campo == "EVOLUCAO"


def test_definicao_campo_validacoes_pydantic():
    def_campo = DefinicaoCampo(
        campo="TESTE",
        rotulo="Teste",
        tipo="categorico",
    )
    assert def_campo.valores == {}
    assert def_campo.validos == []
    assert def_campo.ignorados == []
    assert def_campo.denominador_padrao == "todos"
    assert def_campo.disponibilidade == "disponivel"

    with pytest.raises(ValidationError):
        DefinicaoCampo(
            campo="TESTE2",
            rotulo="Teste 2",
            tipo="tipo_invalido",  # type: ignore
        )

    with pytest.raises(ValidationError):
        DefinicaoCampo(
            campo="TESTE3",
            rotulo="Teste 3",
            tipo="categorico",
            campo_desconhecido="erro",  # extra="forbid"
        )


def test_registro_campos_denominadores_e_ignorados():
    registro = obter_registro_campos()
    for c in ["UTI", "HOSPITAL", "SUPORT_VEN", "EVOLUCAO"]:
        def_c = registro.obter(c)
        assert "9" in def_c.ignorados
        assert "9" in def_c.valores
