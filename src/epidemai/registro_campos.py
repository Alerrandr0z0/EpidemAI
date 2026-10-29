"""
REGISTRO DE CAMPOS E CATÁLOGO NUCLEAR TIPADO DO SIVEP-GRIPE
============================================================
Contrato e registro canônico para metadados, tipos, vocabulários codificados
e regras epidemiológicas (denominadores, ignorados e granularidades).
"""
from __future__ import annotations

import functools
from types import MappingProxyType
from typing import Any, Iterator, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

REGISTRO_VERSAO = "1.0.0"

TipoCampo = Literal["categorico", "codificado", "data", "numerico", "texto"]
DenominadorPadrao = Literal["todos", "registros_com_campo_valido"]
DisponibilidadeCampo = Literal["disponivel", "sem_dados"]


class DefinicaoCampo(BaseModel):
    """Metadados e semântica de um campo analítico do SRAG / SIVEP-Gripe."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    campo: str
    rotulo: str
    tipo: TipoCampo
    valores: dict[str, str] = Field(default_factory=dict)
    validos: list[str] = Field(default_factory=list)
    ignorados: list[str] = Field(default_factory=list)
    nao_aplicavel: list[str] = Field(default_factory=list)
    dimensao: bool = False
    medidas: list[str] = Field(default_factory=list)
    operadores: list[str] = Field(default_factory=lambda: ["="])
    sinonimos: list[str] = Field(default_factory=list)
    denominador_padrao: DenominadorPadrao = "todos"
    disponibilidade: DisponibilidadeCampo = "disponivel"

    def rotulo_valor(self, valor: Any) -> str:
        """Retorna o rótulo legível do valor codificado ou o próprio valor."""
        if valor is None:
            return ""
        chave = str(valor)
        return self.valores.get(chave, chave)


class RegistroCampos(Mapping[str, DefinicaoCampo]):
    """Catálogo imutável de definições de campos do SIVEP-Gripe."""

    def __init__(self, campos: dict[str, DefinicaoCampo] | None = None) -> None:
        dict_interno = dict(campos or {})
        self._campos: dict[str, DefinicaoCampo] = dict_interno
        self._campos_proxy: MappingProxyType[str, DefinicaoCampo] = MappingProxyType(
            self._campos
        )

    @property
    def campos(self) -> MappingProxyType[str, DefinicaoCampo]:
        """Exposição em mappingproxy somente-leitura."""
        return self._campos_proxy

    def obter(self, campo: str) -> DefinicaoCampo:
        """Obtém a definição do campo de forma case-insensitive."""
        normalizado = campo.strip().upper()
        if normalizado not in self._campos:
            raise KeyError(f"Campo '{campo}' não encontrado no registro")
        return self._campos[normalizado]

    def validar_campo(self, campo: str) -> bool:
        """Verifica se o campo é suportado pelo registro."""
        if not isinstance(campo, str):
            return False
        return campo.strip().upper() in self._campos

    def campos_por_tipo(self, tipo: str) -> list[DefinicaoCampo]:
        """Filtra campos registrados pelo tipo analítico."""
        return [c for c in self._campos.values() if c.tipo == tipo]

    # Protocolo Mapping
    def __getitem__(self, key: str) -> DefinicaoCampo:
        return self.obter(key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self.validar_campo(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._campos)

    def __len__(self) -> int:
        return len(self._campos)


# ---------------------------------------------------------------------------
# Catálogo Nuclear Inicial do SIVEP-Gripe (Mossoró)
# ---------------------------------------------------------------------------

BAIRROS_MOSSORO_49 = [
    "ABOLICOES",
    "AEROPORTO",
    "AGROVILA POMAR",
    "ALAGOINHA",
    "ALTO DA ALEGRIA",
    "ALTO DA BELA VISTA",
    "ALTO DA CONCEICAO",
    "ALTO DE SAO MANOEL",
    "ALTO DO SUMARE",
    "AREA RURAL",
    "AREA RURAL DE MOSSORO",
    "ASSENTAMENTO INDEPENDENCIA",
    "BARRINHA",
    "BARROCAS",
    "BELO HORIZONTE",
    "BOA VISTA",
    "BOM JARDIM",
    "BOM JESUS",
    "CENTRO",
    "COSTA E SILVA",
    "DOM JAIME CAMARA",
    "DOZE ANOS",
    "FAZENDA SAO JOAO",
    "GOV DIX SEPT ROSADO",
    "ILHA DE SANTA LUZIA",
    "ITAPETINGA",
    "JUCURI",
    "JUREMA",
    "LAGOA DO MATO",
    "MAISA",
    "MONSENHOR ALFREDO SIMONETI",
    "MONTE CASTELO",
    "NOVA BETANIA",
    "PA JUREMA",
    "PAREDOES",
    "PENITENCIARIA FEDERAL",
    "PINTOS",
    "PLANALTO 13 DE MAIO",
    "REDENCAO",
    "RINCAO",
    "SANTA DELMIRA",
    "SANTA JULIA",
    "SANTO ANTONIO",
    "SITIO CUMURUPIM",
    "SITIO MAISA",
    "SITIO OITICICA",
    "SITIO RIO MORTO",
    "SITIO SAO CRISTOVAO",
    "ZONA RURAL",
]

_VALORES_BAIRRO = {b: b for b in BAIRROS_MOSSORO_49}
_VALORES_BAIRRO["NAO INFORMADO"] = "NAO INFORMADO"

_CAMPOS_NUCLEARES: list[DefinicaoCampo] = [
    DefinicaoCampo(
        campo="CS_SEXO",
        rotulo="Sexo do paciente",
        tipo="codificado",
        valores={"M": "Masculino", "F": "Feminino", "I": "Ignorado"},
        validos=["M", "F"],
        ignorados=["I"],
        dimensao=True,
        medidas=["contagem", "contagem_condicional"],
        operadores=["=", "!=", "em"],
        sinonimos=["sexo", "genero"],
        denominador_padrao="todos",
    ),
    DefinicaoCampo(
        campo="NU_IDADE_N",
        rotulo="Idade (numérico)",
        tipo="numerico",
        valores={},
        validos=[],
        ignorados=[],
        dimensao=False,
        medidas=["media", "minimo", "maximo"],
        operadores=["=", "!=", ">", ">=", "<", "<=", "entre"],
        sinonimos=["idade", "anos", "idade em anos", "idade em meses", "idade em dias"],
        denominador_padrao="todos",
    ),
    DefinicaoCampo(
        campo="TP_IDADE",
        rotulo="Tipo de idade",
        tipo="codificado",
        valores={"1": "Dias", "2": "Meses", "3": "Anos"},
        validos=["1", "2", "3"],
        ignorados=[],
        dimensao=False,
        medidas=[],
        operadores=["=", "!=", "em"],
        sinonimos=["tipo de idade", "unidade de idade"],
        denominador_padrao="todos",
    ),
    DefinicaoCampo(
        campo="BAIRRO_REF",
        rotulo="Bairro de residência",
        tipo="categorico",
        valores=_VALORES_BAIRRO,
        validos=[b for b in _VALORES_BAIRRO if b != "NAO INFORMADO"],
        ignorados=["NAO INFORMADO"],
        dimensao=True,
        medidas=["contagem", "contagem_condicional"],
        operadores=["=", "!=", "em"],
        sinonimos=["bairro", "localidade", "territorio", "bairro de residencia"],
        denominador_padrao="todos",
    ),
    DefinicaoCampo(
        campo="ZONA",
        rotulo="Zona de residência",
        tipo="categorico",
        valores={
            "Urbana": "Urbana",
            "Rural": "Rural",
            "Nao informado": "Não informado",
        },
        validos=["Urbana", "Rural"],
        ignorados=["Nao informado"],
        dimensao=True,
        medidas=["contagem", "contagem_condicional"],
        operadores=["=", "!=", "em"],
        sinonimos=["zona", "zona de residencia", "zona urbana", "zona rural"],
        denominador_padrao="todos",
    ),
    DefinicaoCampo(
        campo="DT_SIN_PRI",
        rotulo="Data dos primeiros sintomas",
        tipo="data",
        valores={},
        validos=[],
        ignorados=[],
        dimensao=True,
        medidas=["minimo", "maximo"],
        operadores=["=", "!=", ">", ">=", "<", "<=", "entre"],
        sinonimos=[
            "primeiros sintomas",
            "data dos primeiros sintomas",
            "sintomas",
            "inicio dos sintomas",
        ],
        denominador_padrao="todos",
    ),
    DefinicaoCampo(
        campo="DT_NOTIFIC",
        rotulo="Data de notificação",
        tipo="data",
        valores={},
        validos=[],
        ignorados=[],
        dimensao=True,
        medidas=["minimo", "maximo"],
        operadores=["=", "!=", ">", ">=", "<", "<=", "entre"],
        sinonimos=["notificacao", "data de notificacao", "notificado"],
        denominador_padrao="todos",
    ),
    DefinicaoCampo(
        campo="DT_EVOLUCA",
        rotulo="Data do desfecho/evolução",
        tipo="data",
        valores={},
        validos=[],
        ignorados=[],
        dimensao=True,
        medidas=["minimo", "maximo"],
        operadores=["=", "!=", ">", ">=", "<", "<=", "entre"],
        sinonimos=["data do obito", "data da cura", "data da evolucao", "data de desfecho"],
        denominador_padrao="todos",
    ),
    DefinicaoCampo(
        campo="DT_INTERNA",
        rotulo="Data de internação",
        tipo="data",
        valores={},
        validos=[],
        ignorados=[],
        dimensao=True,
        medidas=["minimo", "maximo"],
        operadores=["=", "!=", ">", ">=", "<", "<=", "entre"],
        sinonimos=["data de internacao", "data da internacao", "internado em"],
        denominador_padrao="todos",
    ),
    DefinicaoCampo(
        campo="DT_ENTUTI",
        rotulo="Data de entrada na UTI",
        tipo="data",
        valores={},
        validos=[],
        ignorados=[],
        dimensao=True,
        medidas=["minimo", "maximo"],
        operadores=["=", "!=", ">", ">=", "<", "<=", "entre"],
        sinonimos=["data entrada uti", "entrada na uti", "admissao na uti"],
        denominador_padrao="todos",
    ),
    DefinicaoCampo(
        campo="CLASSI_FIN",
        rotulo="Classificação final do caso",
        tipo="codificado",
        valores={
            "1": "Influenza",
            "2": "Outro vírus",
            "3": "Outro agente",
            "4": "Não especificada",
            "5": "COVID-19",
        },
        validos=["1", "2", "3", "4", "5"],
        ignorados=[],
        dimensao=True,
        medidas=["contagem", "contagem_condicional"],
        operadores=["=", "!=", "em"],
        sinonimos=[
            "classificacao",
            "diagnostico",
            "etiologia",
            "covid",
            "covid-19",
            "influenza",
            "srag por covid",
        ],
        denominador_padrao="todos",
    ),
    DefinicaoCampo(
        campo="UTI",
        rotulo="Internação em UTI",
        tipo="codificado",
        valores={"1": "Sim", "2": "Não", "9": "Ignorado"},
        validos=["1", "2"],
        ignorados=["9"],
        dimensao=True,
        medidas=["contagem", "contagem_condicional"],
        operadores=["=", "!=", "em"],
        sinonimos=["uti", "terapia intensiva", "leito de uti"],
        denominador_padrao="registros_com_campo_valido",
    ),
    DefinicaoCampo(
        campo="HOSPITAL",
        rotulo="Hospitalização",
        tipo="codificado",
        valores={"1": "Sim", "2": "Não", "9": "Ignorado"},
        validos=["1", "2"],
        ignorados=["9"],
        dimensao=True,
        medidas=["contagem", "contagem_condicional"],
        operadores=["=", "!=", "em"],
        sinonimos=["hospital", "hospitalizacao", "internado", "internacao"],
        denominador_padrao="registros_com_campo_valido",
    ),
    DefinicaoCampo(
        campo="SUPORT_VEN",
        rotulo="Suporte ventilatório",
        tipo="codificado",
        valores={
            "1": "Sim invasivo",
            "2": "Sim não invasivo",
            "3": "Não",
            "9": "Ignorado",
        },
        validos=["1", "2", "3"],
        ignorados=["9"],
        dimensao=True,
        medidas=["contagem", "contagem_condicional"],
        operadores=["=", "!=", "em"],
        sinonimos=[
            "suporte ventilatorio",
            "ventilacao",
            "intubacao",
            "ventilador",
            "suporte respiratorio",
        ],
        denominador_padrao="registros_com_campo_valido",
    ),
    DefinicaoCampo(
        campo="EVOLUCAO",
        rotulo="Evolução do caso",
        tipo="codificado",
        valores={
            "1": "Cura",
            "2": "Obito",
            "3": "Obito outras causas",
            "9": "Ignorado",
        },
        validos=["1", "2", "3"],
        ignorados=["9"],
        dimensao=True,
        medidas=["contagem", "contagem_condicional"],
        operadores=["=", "!=", "em"],
        sinonimos=["evolucao", "desfecho", "obito", "morte", "cura", "falecimento"],
        denominador_padrao="registros_com_campo_valido",
    ),
]


@functools.lru_cache(maxsize=1)
def obter_registro_campos() -> RegistroCampos:
    """Retorna a instância canônica e imutável do catálogo nuclear do SRAG."""
    dicionario = {c.campo: c for c in _CAMPOS_NUCLEARES}
    return RegistroCampos(dicionario)
