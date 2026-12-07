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
CODIGOS = frozenset(
    {"denied", "unavailable", "cache_degraded", "timeout", "contract_invalid"}
)


class Fechado(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Parametro(Fechado):
    tipo: Literal["inteiro", "texto", "numero", "booleano"]
    nome_http: str
    obrigatorio: bool = True
    apenas_negacao: bool = False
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
    parametros: dict[str, Parametro]
    fixos: dict[str, str] = {}
    campo_resultado: str
    tipo_resultado: Literal["inteiro", "numero"] = "inteiro"
    rotulo: str
    unidade: str
    fonte: str
    campos_qualidade: dict[str, str] = {}
    metricas_suportadas: list[str] = Field(default_factory=list)
    dimensoes_suportadas: list[str] = Field(default_factory=list)
    escopo_fixo_aceito: list[str] = Field(default_factory=list)
    granularidade_temporal: Literal["ano", "mes", "semana_epidemiologica", "dia"] | None = None
    granularidade_geografica: Literal["pais", "uf", "municipio", "bairro", "fixo"] | None = None
    permite_comparacao: bool = False
    permite_serie: bool = False
    shadow_labels: dict[str, str] | None = None

    @model_validator(mode="after")
    def validar(self) -> Operacao:
        if self.shadow_labels is not None:
            for k, v in self.shadow_labels.items():
                if not k.strip() or not v.strip():
                    raise ValueError("shadow_labels inválidos")
        if not self.recorte_publico.strip() or len(self.recorte_publico) > 4000:
            raise ValueError("recorte público obrigatório e limitado")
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

    @model_validator(mode="after")
    def validar(self) -> Catalogo:
        ids = [op.id for op in self.operacoes]
        if len(ids) != len(set(ids)):
            raise ValueError("IDs duplicados")
        return self

    @classmethod
    def carregar(cls, path: str | Path) -> Catalogo:
        with Path(path).open("rb") as arquivo:
            dados = arquivo.read(256 * 1024 + 1)
        if len(dados) > 256 * 1024:
            raise ValueError("catálogo excede limite")
        return cast(Catalogo, cls.model_validate_json(dados))


class Planejamento(Fechado):
    acao: Literal["consultar", "clarificar", "documental", "nao_suportado"]
    operacao: str | None
    argumentos: dict[str, Primitivo]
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


def _montar_params_http(operacao: Operacao, argumentos: Any) -> dict[str, str]:
    try:
        operacao.validar_argumentos(argumentos)
    except (ValueError, TypeError, OverflowError):
        raise ConsultaExternaIndisponivel("contract_invalid") from None
    params = dict(operacao.fixos)
    for nome, valor in argumentos.items():
        params[operacao.parametros[nome].nome_http] = (
            str(valor).lower() if type(valor) is bool else str(valor)
        )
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


def _extrair_payload_sucesso(operacao: Operacao, dados: Any) -> tuple[int | float, dict[str, Any]]:
    valor = dados.get(operacao.campo_resultado) if isinstance(dados, dict) else None
    if operacao.tipo_resultado == "numero":
        if type(valor) not in (int, float) or not isinstance(valor, (int, float)) or not math.isfinite(valor) or valor < 0:
            raise ConsultaExternaIndisponivel("contract_invalid")
    elif not isinstance(valor, int) or isinstance(valor, bool) or valor < 0:
        raise ConsultaExternaIndisponivel("contract_invalid")
    numero_valido: int | float = valor
    qualidade: dict[str, Any] = {}
    for nome, campo in operacao.campos_qualidade.items():
        if campo not in dados:
            continue
        item = dados[campo]
        if not _item_qualidade_valido(nome, item):
            raise ConsultaExternaIndisponivel("contract_invalid")
        qualidade[nome] = item
    return numero_valido, qualidade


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
    return dict(operacao=operacao.id, argumentos=dict(argumentos), valor=valor,
                rotulo=operacao.rotulo, unidade=operacao.unidade, fonte=operacao.fonte,
                recorte_publico=operacao.recorte_publico, qualidade=qualidade)
