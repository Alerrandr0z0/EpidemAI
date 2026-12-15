"""Consultas públicas declarativas; não habilita integração ou decisão semântica."""
from __future__ import annotations

from collections.abc import Iterable
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .contratos import ClienteChatConsulta

Primitivo = str | int | float | bool
ValorArgumento = Primitivo | list[Primitivo]
TipoResultado = Literal[
    "inteiro",
    "numero",
    "ranking",
    "distribuicao",
    "serie_temporal",
    "comparacao",
    "proporcao",
    "tabela",
]
PapelParametro = Literal[
    "filtro",
    "dimensao",
    "limite",
    "ordem",
    "alvo",
    "metrica",
    "granularidade",
]
CODIGOS = frozenset(
    {"denied", "unavailable", "cache_degraded", "timeout", "contract_invalid"}
)
_MAX_ITENS_RESULTADO = 500
MAX_CATALOGO_BYTES = 256 * 1024


class Fechado(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Parametro(Fechado):
    tipo: Literal["inteiro", "texto", "numero", "booleano"]
    nome_http: str
    obrigatorio: bool = True
    multiplo: bool = False
    apenas_negacao: bool = False
    papel: PapelParametro | None = None
    minimo: int | float | None = None
    maximo: int | float | None = None
    enum: list[Primitivo] | None = None
    aliases: dict[str, list[str]] | None = None
    aliases_numericos: dict[str, int | float] | None = None
    descricao: str | None = None

    @model_validator(mode="after")
    def validar(self) -> Parametro:
        if self.descricao is not None and len(self.descricao) > 500:
            raise ValueError("descrição do parâmetro excede 500 caracteres")
        if not self.nome_http or not self.nome_http.strip():
            raise ValueError("nome_http inválido")
        for limite in (self.minimo, self.maximo):
            if limite is not None and (type(limite) not in (int, float) or not math.isfinite(limite)):
                raise ValueError("limite inválido")
        if self.tipo not in ("inteiro", "numero") and (
            self.minimo is not None or self.maximo is not None
        ):
            raise ValueError("limites exigem número")
        if self.minimo is not None and self.maximo is not None and self.minimo > self.maximo:
            raise ValueError("limites invertidos")
        if self.enum is not None:
            if not self.enum:
                raise ValueError("enum vazio")
            for valor in self.enum:
                self.validar_valor(valor, verificar_enum=False)
        if self.aliases is not None:
            if self.enum is None:
                raise ValueError("aliases exigem enum")
            valores_enum = {str(valor) for valor in self.enum}
            for chave, sinonimos in self.aliases.items():
                if chave not in valores_enum or not sinonimos or any(not s.strip() for s in sinonimos):
                    raise ValueError("aliases inválidos")
        if self.aliases_numericos is not None:
            if self.tipo not in ("inteiro", "numero"):
                raise ValueError("aliases_numericos exigem parâmetro numérico")
            for termo, valor in self.aliases_numericos.items():
                if not termo.strip():
                    raise ValueError("termo de alias numérico vazio")
                self.validar_valor(valor, verificar_enum=False)
        return self

    def validar_valor(self, valor: Any, *, verificar_enum: bool = True) -> None:
        if self.multiplo and type(valor) is list:
            if not valor or len(valor) > 50:
                raise ValueError("lista inválida")
            for item in valor:
                self._validar_escalar(item, verificar_enum=verificar_enum)
            return
        self._validar_escalar(valor, verificar_enum=verificar_enum)

    def _validar_escalar(self, valor: Any, *, verificar_enum: bool = True) -> None:
        tipos: dict[str, tuple[type[Any], ...]] = {
            "inteiro": (int,),
            "texto": (str,),
            "numero": (int, float),
            "booleano": (bool,),
        }
        if type(valor) not in tipos[self.tipo]:
            raise ValueError("tipo inválido")
        if type(valor) in (int, float):
            if not math.isfinite(valor):
                raise ValueError("número inválido")
            if self.minimo is not None and valor < self.minimo:
                raise ValueError("mínimo")
            if self.maximo is not None and valor > self.maximo:
                raise ValueError("máximo")
        if verificar_enum and self.enum is not None and not any(
            type(valor) is type(item) and valor == item for item in self.enum
        ):
            raise ValueError("enum")


def _validar_qualidade_operacao(campos_qualidade: dict[str, str], campo_resultado: str) -> None:
    campos = list(campos_qualidade.values())
    if (
        set(campos_qualidade) - {"corte", "completude", "avisos"}
        or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", c) for c in campos)
        or len(campos) != len(set(campos))
        or campo_resultado in campos
    ):
        raise ValueError("mapeamento de qualidade inválido")


def _validar_url_operacao(raw_url: str) -> None:
    url = urlsplit(raw_url)
    if (
        url.scheme not in ("http", "https") or not url.hostname
        or url.username is not None or url.password is not None
        or "?" in raw_url or "#" in raw_url
        or any(c.isspace() or ord(c) < 32 for c in raw_url)
    ):
        raise ValueError("URL inválida")
    try:
        url.port
    except ValueError:
        raise ValueError("porta inválida") from None


def _validar_identificadores_operacao(
    op_id: str,
    campo_resultado: str,
    parametros: dict[str, Parametro],
    fixos: dict[str, str],
) -> None:
    if not op_id or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", campo_resultado):
        raise ValueError("identificador inválido")
    nomes = [p.nome_http for p in parametros.values()]
    if any(not k for k in parametros) or len(nomes) != len(set(nomes)) or set(nomes) & fixos.keys():
        raise ValueError("colisão de parâmetros")


class Operacao(Fechado):
    id: str
    descricao: str
    recorte_publico: str
    url: str
    parametros: dict[str, Parametro] = Field(default_factory=dict)
    herdar_parametros: list[str] = Field(default_factory=list)
    fixos: dict[str, str] = Field(default_factory=dict)
    campo_resultado: str
    caminho_dados: list[str] | None = None
    tipo_resultado: TipoResultado = "inteiro"
    campo_chave: str | None = None
    campo_valor: str | None = None
    campos_exibicao: list[str] = Field(default_factory=list)
    rotulo: str
    unidade: str
    fonte: str
    campos_qualidade: dict[str, str] = Field(default_factory=dict)
    metricas_suportadas: list[str] = Field(default_factory=list)
    dimensoes_suportadas: list[str] = Field(default_factory=list)
    escopo_fixo_aceito: list[str] = Field(default_factory=list)
    granularidade_temporal: Literal["ano", "mes", "semana_epidemiologica", "dia"] | None = None
    granularidade_geografica: Literal["pais", "uf", "municipio", "bairro", "fixo"] | None = None
    permite_comparacao: bool = False
    permite_serie: bool = False
    permite_agrupamento: bool = False
    permite_proporcao: bool = False
    shadow_labels: dict[str, str] | None = None

    @model_validator(mode="after")
    def validar(self) -> Operacao:
        if self.shadow_labels is not None:
            for k, v in self.shadow_labels.items():
                if not k.strip() or not v.strip():
                    raise ValueError("shadow_labels inválidos")
        if not self.recorte_publico.strip() or len(self.recorte_publico) > 4000:
            raise ValueError("recorte público obrigatório e limitado")
        if self.caminho_dados is not None:
            if not self.caminho_dados or any(
                not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", seg) for seg in self.caminho_dados
            ):
                raise ValueError("caminho_dados inválido")
        for col in (self.campo_chave, self.campo_valor, *self.campos_exibicao):
            if col is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", col):
                raise ValueError("identificador de coluna inválido")
        _validar_qualidade_operacao(self.campos_qualidade, self.campo_resultado)
        _validar_url_operacao(self.url)
        _validar_identificadores_operacao(self.id, self.campo_resultado, self.parametros, self.fixos)
        return self

    def validar_argumentos(self, argumentos: Any) -> None:
        if type(argumentos) is not dict:
            raise ValueError("argumentos incompletos ou extras")
        if argumentos.keys() - self.parametros.keys():
            raise ValueError("argumentos incompletos ou extras")
        obrigatorios = {nome for nome, param in self.parametros.items() if param.obrigatorio}
        if obrigatorios - argumentos.keys():
            raise ValueError("argumentos incompletos ou extras")
        for nome, valor in argumentos.items():
            self.parametros[nome].validar_valor(valor)


class Catalogo(Fechado):
    operacoes: list[Operacao]
    parametros_comuns: dict[str, dict[str, Parametro]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validar(self) -> Catalogo:
        ids = [op.id for op in self.operacoes]
        if len(ids) != len(set(ids)):
            raise ValueError("IDs duplicados")
        if any(op.herdar_parametros for op in self.operacoes):
            resolvidas: list[Operacao] = []
            for op in self.operacoes:
                if not op.herdar_parametros:
                    resolvidas.append(op)
                    continue
                combinados: dict[str, Parametro] = {}
                for grupo in op.herdar_parametros:
                    if grupo not in self.parametros_comuns:
                        raise ValueError(f"grupo de parâmetros desconhecido: {grupo}")
                    combinados.update(self.parametros_comuns[grupo])
                combinados.update(op.parametros)
                nova_op = Operacao.model_validate(
                    {
                        **op.model_dump(),
                        "parametros": {k: v.model_dump() for k, v in combinados.items()},
                        "herdar_parametros": [],
                    }
                )
                resolvidas.append(nova_op)
            object.__setattr__(self, "operacoes", resolvidas)
        return self

    @classmethod
    def carregar(cls, path: str | Path) -> Catalogo:
        with Path(path).open("rb") as arquivo:
            dados = arquivo.read(MAX_CATALOGO_BYTES + 1)
        if len(dados) > MAX_CATALOGO_BYTES:
            raise ValueError("catálogo excede limite")
        return cast(Catalogo, cls.model_validate_json(dados))


class Planejamento(Fechado):
    acao: Literal["consultar", "clarificar", "documental", "nao_suportado"]
    operacao: str | None
    argumentos: dict[str, ValorArgumento]
    esclarecimento: str | None
    restricoes_nao_mapeadas: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validar(self) -> Planejamento:
        if self.acao == "consultar":
            if self.operacao is None or self.esclarecimento is not None:
                raise ValueError("consulta inconsistente")
            if self.restricoes_nao_mapeadas:
                raise ValueError("consulta não pode conter restrições não mapeadas")
        elif self.operacao is not None or self.argumentos:
            raise ValueError("ação sem execução inconsistente")
        if self.acao in ("clarificar", "nao_suportado") and not self.esclarecimento:
            raise ValueError("esclarecimento obrigatório")
        return self


def planejar(
    pergunta: str,
    historico: Iterable[dict[str, Any]],
    catalogo: Catalogo,
    llm: ClienteChatConsulta,
) -> Planejamento:
    """Valida estrutura, não garante correção semântica da decisão do LLM."""
    try:
        publico = [
            {"id": op.id, "descricao": op.descricao,
             "recorte_publico": op.recorte_publico, "parametros": {
                nome: parametro.model_dump(exclude={"nome_http"})
                for nome, parametro in op.parametros.items()
            }} for op in catalogo.operacoes
        ]
        sistema = (
            "Retorne somente um objeto JSON com TODOS os campos: acao "
            "(consultar|clarificar|documental), operacao (string|null), argumentos "
            "(objeto de primitivos), esclarecimento (string|null). Não adicione campos. "
            "consultar exige operação existente, TODOS os parâmetros, tipos exatos, "
            "limites e enum, sem extras, esclarecimento null. Não invente capacidades. "
            "Cada argumento deve aparecer literalmente na pergunta ATUAL; não herde "
            "valores do histórico. Elipses exigem clarificar. Booleanos precisam de "
            "true/false literal. Retorne todos os campos obrigatórios e nenhum conteúdo extra. "
            "Restrições não suportadas, dependências, fórmulas ou derivações exigem "
            "clarificar, nunca documental como fallback. clarificar exige operacao null, "
            "argumentos {}, esclarecimento não vazio. documental só para pergunta "
            "documental, operacao null e argumentos {}. Não execute scripts/SQL. "
            "Catálogo declarativo público (todos os parâmetros são obrigatórios):\n"
            + json.dumps(publico, ensure_ascii=False, allow_nan=False)
        )
        mensagens = [{"role": "system", "content": sistema}]
        for item in list(historico)[-10:]:
            if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str):
                mensagens.append({"role": item["role"], "content": item["content"][:4000]})
        mensagens.append({"role": "user", "content": pergunta[:8000]})
        texto = llm.chat(mensagens, max_tokens=300).strip()
        if texto.startswith("```json\n") and texto.endswith("\n```"):
            texto = texto[8:-4]
        plano = cast(Planejamento, Planejamento.model_validate(json.loads(texto)))
        if plano.acao == "consultar":
            op = next(op for op in catalogo.operacoes if op.id == plano.operacao)
            op.validar_argumentos(plano.argumentos)
            for valor in plano.argumentos.values():
                literal = str(valor).lower() if type(valor) is bool else str(valor)
                if not literal or re.search(
                    r"(?<!\w)" + re.escape(literal) + r"(?!\w)", pergunta
                ) is None:
                    raise ValueError("argumento sem evidência literal")
        return plano
    except Exception:
        return Planejamento(acao="clarificar", operacao=None, argumentos={},
                            esclarecimento="Não foi possível validar a consulta. Esclareça o pedido.")


class ConsultaExternaIndisponivel(Exception):
    def __init__(self, codigo: str) -> None:
        self.codigo = codigo if codigo in CODIGOS else "unavailable"
        super().__init__(self.codigo)


def _formatar_param_http(valor: Primitivo) -> str:
    return str(valor).lower() if type(valor) is bool else str(valor)


def _montar_params_http(operacao: Operacao, argumentos: Any) -> list[tuple[str, str]]:
    try:
        operacao.validar_argumentos(argumentos)
    except (ValueError, TypeError, OverflowError):
        raise ConsultaExternaIndisponivel("contract_invalid") from None
    params: list[tuple[str, str]] = list(operacao.fixos.items())
    for nome, valor in argumentos.items():
        chave_http = operacao.parametros[nome].nome_http
        if type(valor) is list:
            for item in valor:
                params.append((chave_http, _formatar_param_http(item)))
        else:
            params.append((chave_http, _formatar_param_http(valor)))
    return params


def _ler_json_resposta(resposta: httpx.Response) -> Any:
    if resposta.status_code in (401, 403):
        raise ConsultaExternaIndisponivel("denied")
    if resposta.status_code not in (200, 503):
        raise ConsultaExternaIndisponivel("unavailable")
    corpo = bytearray()
    for parte in resposta.iter_bytes(chunk_size=8192):
        corpo.extend(parte)
        if len(corpo) > 128 * 1024:
            raise ConsultaExternaIndisponivel("contract_invalid")
    try:
        dados = json.loads(corpo)
    except (ValueError, UnicodeError):
        raise ConsultaExternaIndisponivel("contract_invalid") from None
    if resposta.status_code == 503:
        detalhe = dados.get("detail") if isinstance(dados, dict) else None
        codigo = detalhe.get("code") if isinstance(detalhe, dict) else None
        raise ConsultaExternaIndisponivel(
            codigo if isinstance(codigo, str) and codigo in CODIGOS else "unavailable"
        )
    return dados


def _item_qualidade_valido(nome: str, item: Any) -> bool:
    if item is None:
        return True
    if nome == "corte":
        return type(item) is str and len(item) <= 2000
    if nome == "completude":
        return type(item) is bool or (type(item) is str and len(item) <= 2000)
    if nome == "avisos":
        return type(item) is list and len(item) <= 20 and all(type(v) is str and len(v) <= 2000 for v in item)
    return False


def _validar_valor_item_estrutura(valor: Any) -> bool:
    if valor is None:
        return True
    if type(valor) in (str, int, bool):
        return True
    if type(valor) is float:
        return math.isfinite(valor)
    return False


def _resolver_alvo_dados(operacao: Operacao, dados: Any) -> Any:
    if not isinstance(dados, dict):
        return None
    if operacao.caminho_dados:
        atual: Any = dados
        for seg in operacao.caminho_dados:
            if not isinstance(atual, dict) or seg not in atual:
                return None
            atual = atual[seg]
        return atual
    return dados.get(operacao.campo_resultado)


def _extrair_qualidade(operacao: Operacao, dados: Any) -> dict[str, Any]:
    qualidade: dict[str, Any] = {}
    if not isinstance(dados, dict):
        return qualidade
    fonte_qual = dados.get("qualidade") if isinstance(dados.get("qualidade"), dict) else None
    for nome, campo in operacao.campos_qualidade.items():
        if campo in dados:
            item = dados[campo]
        elif fonte_qual is not None and campo in fonte_qual:
            item = fonte_qual[campo]
        else:
            continue
        if not _item_qualidade_valido(nome, item):
            raise ConsultaExternaIndisponivel("contract_invalid")
        qualidade[nome] = item
    return qualidade


def _validar_lista_estruturada(operacao: Operacao, bruto: Any) -> list[dict[str, Any]]:
    if not isinstance(bruto, list) or len(bruto) > _MAX_ITENS_RESULTADO:
        raise ConsultaExternaIndisponivel("contract_invalid")
    itens: list[dict[str, Any]] = []
    for row in bruto:
        if not isinstance(row, dict):
            raise ConsultaExternaIndisponivel("contract_invalid")
        if operacao.campo_chave and operacao.campo_chave not in row:
            raise ConsultaExternaIndisponivel("contract_invalid")
        if operacao.campo_valor and operacao.campo_valor not in row:
            raise ConsultaExternaIndisponivel("contract_invalid")
        limpo: dict[str, Any] = {}
        for k, v in row.items():
            if not isinstance(k, str) or not _validar_valor_item_estrutura(v):
                raise ConsultaExternaIndisponivel("contract_invalid")
            limpo[k] = v
        itens.append(limpo)
    return itens


def _validar_proporcao(bruto: Any) -> dict[str, Any]:
    if not isinstance(bruto, dict):
        raise ConsultaExternaIndisponivel("contract_invalid")
    pct = bruto.get("percentual")
    num = bruto.get("numerador")
    den = bruto.get("denominador")
    for campo_num in (pct, num, den):
        if (
            isinstance(campo_num, bool)
            or not isinstance(campo_num, (int, float))
            or not math.isfinite(campo_num)
            or campo_num < 0
        ):
            raise ConsultaExternaIndisponivel("contract_invalid")
    assert isinstance(pct, (int, float))
    saida: dict[str, Any] = {
        "percentual": float(pct),
        "numerador": num,
        "denominador": den,
    }
    for extra in ("rotulo_numerador", "rotulo_denominador", "recorte"):
        if extra in bruto and isinstance(bruto[extra], str):
            saida[extra] = bruto[extra]
    return saida


def _extrair_payload_sucesso(operacao: Operacao, dados: Any) -> tuple[Any, dict[str, Any]]:
    bruto = _resolver_alvo_dados(operacao, dados)
    qualidade = _extrair_qualidade(operacao, dados)
    if operacao.tipo_resultado == "numero":
        if (
            isinstance(bruto, bool)
            or not isinstance(bruto, (int, float))
            or not math.isfinite(bruto)
            or bruto < 0
        ):
            raise ConsultaExternaIndisponivel("contract_invalid")
        return bruto, qualidade
    if operacao.tipo_resultado == "inteiro":
        if not isinstance(bruto, int) or isinstance(bruto, bool) or bruto < 0:
            raise ConsultaExternaIndisponivel("contract_invalid")
        return bruto, qualidade
    if operacao.tipo_resultado == "proporcao":
        return _validar_proporcao(bruto), qualidade
    return _validar_lista_estruturada(operacao, bruto), qualidade


def executar(operacao: Operacao, argumentos: Any, *, client: httpx.Client | None = None) -> dict[str, Any]:
    params = _montar_params_http(operacao, argumentos)
    if client is None:
        with httpx.Client() as proprio:
            return executar(operacao, argumentos, client=proprio)
    try:
        with client.stream("GET", operacao.url, params=params,
                           timeout=10.0, follow_redirects=False) as resposta:
            dados = _ler_json_resposta(resposta)
            valor, qualidade = _extrair_payload_sucesso(operacao, dados)
    except httpx.TimeoutException:
        raise ConsultaExternaIndisponivel("timeout") from None
    except httpx.HTTPError:
        raise ConsultaExternaIndisponivel("unavailable") from None
    saida: dict[str, Any] = dict(
        operacao=operacao.id,
        argumentos=dict(argumentos),
        valor=valor,
        rotulo=operacao.rotulo,
        unidade=operacao.unidade,
        fonte=operacao.fonte,
        recorte_publico=operacao.recorte_publico,
        qualidade=qualidade,
    )
    if operacao.tipo_resultado not in ("inteiro", "numero"):
        saida["tipo_resultado"] = operacao.tipo_resultado
    if operacao.campo_chave:
        saida["campo_chave"] = operacao.campo_chave
    if operacao.campo_valor:
        saida["campo_valor"] = operacao.campo_valor
    if operacao.campos_exibicao:
        saida["campos_exibicao"] = list(operacao.campos_exibicao)
    return saida
