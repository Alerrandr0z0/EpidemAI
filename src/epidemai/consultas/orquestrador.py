"""Propostas de leitura com confirmação explícita e assinada.

Tokens podem ser reapresentados durante o TTL: apenas leituras são suportadas.
Segredos efêmeros invalidam propostas após reinício. Não há estado de conversa.
"""
from __future__ import annotations

import base64
from collections.abc import Callable, Iterable
import hashlib
import hmac
import html
import json
import math
import re
import secrets
import time
from typing import Any, cast
import unicodedata

import httpx

from .catalogo import (
    Catalogo,
    ConsultaExternaIndisponivel,
    Fechado,
    Operacao,
    Primitivo,
    executar,
    planejar,
)
from .contratos import AvaliacaoConsulta, ClienteChatConsulta, PlanejadorConsultas


_RE_ESCOPO_ACUMULADO = re.compile(
    r"\b(acumulad[oa]s?|todos\s+os\s+anos|serie\s+historica|historico\s+completo|no\s+geral|ao\s+todo|desde\s+o\s+inicio)\b"
)


def _norm_pergunta_sem_acentos(texto: str) -> str:
    txt = unicodedata.normalize("NFKD", texto)
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", txt).strip().lower()


def _documental_direto(pergunta: str) -> bool:
    """Reconhece só definições de uma palavra; não é classificador geral.

    Aceita «O que é X[?]» ou «Defina X[.]», com X alfabético Unicode.
    NFC é usado apenas na correspondência, sem alterar o payload original.
    """
    texto = unicodedata.normalize("NFC", pergunta).strip()
    match = re.fullmatch(r"(?:O que é (.+?)\??|Defina (.+?)\.?)", texto,
                         flags=re.IGNORECASE)
    return bool(match and (match[1] or match[2]).isalpha())


def _qualidade(op: Operacao, qualidade: dict[str, Any]) -> str:
    partes = ["Fonte e recorte declarados"]
    if not ({"corte", "completude"} & op.campos_qualidade.keys()):
        partes.append("Corte/completude não disponibilizados neste contrato")
    for chave, rotulo in (("corte", "Corte"), ("completude", "Completude")):
        if chave not in op.campos_qualidade:
            if {"corte", "completude"} & op.campos_qualidade.keys():
                partes.append(f"{rotulo} não disponibilizado neste contrato")
        elif chave not in qualidade:
            partes.append(f"{rotulo} não informado na resposta")
        else:
            partes.append(f"{rotulo} informado pela fonte: {html.escape(_json(qualidade[chave]))}")
    if "avisos" in qualidade:
        partes.append("Avisos da fonte: " + html.escape(_json(qualidade["avisos"])))
    return "; ".join(partes)


def _json(valor: Any) -> str:
    return json.dumps(valor, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _b64(valor: bytes) -> str:
    return base64.urlsafe_b64encode(valor).decode("ascii").rstrip("=")


def _decode(valor: str) -> bytes:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", valor):
        raise ValueError("base64 inválido")
    dados = base64.urlsafe_b64decode(valor + "=" * (-len(valor) % 4))
    if _b64(dados) != valor:
        raise ValueError("base64 não canônico")
    return dados


class _Confirmacao(Fechado):
    operacao: str
    args: dict[str, Primitivo]
    digestcatalog: str
    exp: int | float


def _envelope(
    resposta: str,
    selo: str,
    rota: str,
    motivo: str,
    *,
    fonte: str | None = None,
    aviso: str = "",
) -> dict[str, Any]:
    return {
        "resposta": resposta, "selo": selo,
        "fontes": [] if fonte is None else [
            {"n": 1, "citacao": fonte, "pagina": None, "trecho": aviso}
        ],
        "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": aviso},
        "rota": rota, "motivo": motivo,
    }


class ServicoConsultas:
    def __init__(
        self,
        catalogo: Catalogo,
        llm: ClienteChatConsulta | None = None,
        *,
        client: httpx.Client | None = None,
        segredo: bytes | None = None,
        relogio: Callable[[], int | float] = time.time,
        planejador: PlanejadorConsultas | None = None,
    ) -> None:
        if segredo is not None and (not isinstance(segredo, bytes) or len(segredo) < 32):
            raise ValueError("segredo deve conter ao menos 32 bytes")
        if llm is None and planejador is None:
            raise ValueError("llm ou planejador deve ser informado")
        self.catalogo = catalogo
        self.llm = llm
        self._planejador = planejador
        self.client = client
        self._segredo = segredo if segredo is not None else secrets.token_bytes(32)
        self._relogio = relogio

    def _digest(self) -> str:
        return hashlib.sha256(_json(self.catalogo.model_dump()).encode()).hexdigest()

    def _agora(self) -> int | float:
        agora = self._relogio()
        if type(agora) not in (int, float) or not math.isfinite(agora):
            raise ValueError("relógio inválido")
        return agora

    def _assinar(self, operacao: str, argumentos: dict[str, Primitivo]) -> tuple[str, int | float]:
        exp = self._agora() + 300
        payload = _Confirmacao(operacao=operacao, args=argumentos,
                               digestcatalog=self._digest(), exp=exp)
        corpo = _b64(_json(payload.model_dump()).encode())
        assinatura = _b64(hmac.digest(self._segredo, corpo.encode(), "sha256"))
        token = corpo + "." + assinatura
        if len(token) > 8192:
            raise ValueError("proposta excede limite")
        return token, exp

    def _validar(self, token: str) -> tuple[Operacao, dict[str, Primitivo]]:
        if type(token) is not str or not 0 < len(token) <= 8192:
            raise ValueError("token inválido")
        corpo, assinatura = token.split(".")
        esperado = hmac.digest(self._segredo, corpo.encode("ascii"), "sha256")
        if not hmac.compare_digest(_decode(assinatura), esperado):
            raise ValueError("assinatura inválida")
        payload = cast(_Confirmacao, _Confirmacao.model_validate(json.loads(_decode(corpo))))
        agora = self._agora()
        if (type(payload.exp) not in (int, float) or not math.isfinite(payload.exp)
                or payload.exp <= agora or payload.exp > agora + 300
                or not hmac.compare_digest(payload.digestcatalog, self._digest())):
            raise ValueError("proposta inválida")
        op = next(op for op in self.catalogo.operacoes if op.id == payload.operacao)
        op.validar_argumentos(payload.args)
        return op, dict(payload.args)

    @staticmethod
    def _recusar(codigo: str, *, confirmacao: bool = False) -> dict[str, Any]:
        texto = ("Confirmação inválida ou expirada. Peça uma nova proposta."
                 if confirmacao else "Não foi possível concluir a consulta. Esclareça o pedido.")
        return _envelope(texto, "SEM_RESPOSTA", "CLARIFICAR", codigo)

    @staticmethod
    def _recusar_nao_suportado(
        codigo: str,
        catalogo: Catalogo,
        restricoes: Iterable[str] = (),
    ) -> dict[str, Any]:
        if not catalogo.operacoes:
            texto = "Não há operações analíticas disponíveis no catálogo configurado."
        else:
            recortes = "; ".join(f"{op.id}: {op.recorte_publico}" for op in catalogo.operacoes[:3])
            detalhe = ", ".join(list(restricoes)[:3])
            sufixo = f" Restrições não suportadas: {detalhe}." if detalhe else ""
            texto = (
                "Não é possível atender a esse pedido com o catálogo disponível."
                f"{sufixo} Escopos disponíveis: {recortes}."
            )
        return _envelope(texto, "SEM_RESPOSTA", "NAO_RESPONDIVEL", codigo)

    def _planejar_interno(
        self,
        pergunta: str,
        historico: Iterable[dict[str, Any]],
    ) -> Any:
        if self._planejador is not None:
            return self._planejador.planejar(pergunta, list(historico))
        assert self.llm is not None
        return planejar(pergunta, historico, self.catalogo, self.llm)

    def _montar_proposta(self, plano: Any) -> dict[str, Any]:
        if plano.acao == "nao_suportado":
            restricoes = getattr(plano, "restricoes_nao_mapeadas", ())
            codigo = "catalog_empty" if "catalog_empty" in restricoes else "unsupported_by_catalog"
            return self._recusar_nao_suportado(codigo, self.catalogo, restricoes)
        if plano.acao != "consultar":
            return self._recusar("clarification_required")
        try:
            op = next(op for op in self.catalogo.operacoes if op.id == plano.operacao)
            op.validar_argumentos(plano.argumentos)
            token, expira = self._assinar(op.id, plano.argumentos)
        except (ValueError, TypeError, StopIteration, OverflowError):
            return self._recusar("contract_invalid")
        texto = (
            f"Proposta de consulta. Fonte: {op.fonte}.\n"
            f"Operação: {op.id} — {op.descricao}.\n"
            f"Restrições fixas do provedor: {op.recorte_publico};\n"
            f"Parâmetros desta consulta: {html.escape(_json(plano.argumentos))};\n"
            "Outros filtros mencionados na pergunta NÃO foram validados; "
            "confirme somente se o escopo mostrado corresponde ao pedido."
        )
        resposta = _envelope(texto, "SEM_RESPOSTA", "CONFIRMAR", "confirmation_required",
                             fonte=op.fonte)
        resposta["proposta_consulta"] = {
            "token": token, "operacao": op.id, "descricao": op.descricao,
            "argumentos": dict(plano.argumentos), "fonte": op.fonte,
            "rotulo": op.rotulo, "unidade": op.unidade, "expira_em": expira,
            "recorte_publico": op.recorte_publico,
        }
        return resposta

    def responder_analitico(
        self,
        pergunta: str,
        historico: Iterable[dict[str, Any]],
    ) -> dict[str, Any]:
        """Planeja pedido já roteado como analítico, sem fallback para documental."""
        plano = self._planejar_interno(pergunta, historico)
        if plano.acao == "documental":
            return self._recusar("clarification_required")
        return self._montar_proposta(plano)

    def avaliar_consulta(
        self,
        pergunta: str,
        historico: Iterable[dict[str, Any]] = (),
    ) -> AvaliacaoConsulta:
        """Avalia escopo e planeja em passagem única para evitar inferência repetida."""
        if self._planejador is None or not self.catalogo.operacoes:
            return AvaliacaoConsulta(acao="clarificar", pronta=False, resposta=None)
        plano = self._planejar_interno(pergunta, historico)
        acao = str(getattr(plano, "acao", "clarificar"))
        if acao == "nao_suportado":
            return AvaliacaoConsulta(
                acao="nao_suportado",
                pronta=False,
                resposta=self._montar_proposta(plano),
            )
        if acao == "consultar":
            pronta = bool(getattr(plano, "argumentos", None)) or bool(
                _RE_ESCOPO_ACUMULADO.search(_norm_pergunta_sem_acentos(pergunta))
            )
            return AvaliacaoConsulta(
                acao="consultar",
                pronta=pronta,
                resposta=self._montar_proposta(plano) if pronta else None,
            )
        return AvaliacaoConsulta(acao=acao, pronta=False, resposta=None)

    def verificar_fora_catalogo(self, pergunta: str) -> dict[str, Any] | None:
        """Retorna recusa NAO_RESPONDIVEL quando há restrição fora do catálogo."""
        if self._planejador is None:
            return None
        av = self.avaliar_consulta(pergunta, ())
        if av.acao == "nao_suportado":
            return av.resposta
        return None

    def verificar_consulta_pronta(self, pergunta: str) -> bool:
        """Indica se o planejador já resolve uma operação com parâmetros explícitos ou acumulada."""
        if self._planejador is None:
            return False
        return self.avaliar_consulta(pergunta, ()).pronta

    def responder(
        self,
        pergunta: str,
        historico: Iterable[dict[str, Any]],
        confirmacao: str | None = None,
    ) -> dict[str, Any] | None:
        """Sem token, apenas propõe. Com token, ignora pergunta e histórico."""
        if confirmacao is not None:
            try:
                op, argumentos = self._validar(confirmacao)
            except (ValueError, TypeError, StopIteration, OverflowError):
                return self._recusar("confirmation_invalid", confirmacao=True)
            try:
                resultado = executar(op, argumentos, client=self.client)
            except ConsultaExternaIndisponivel as erro:
                return self._recusar(erro.codigo)
            aviso = _qualidade(op, resultado["qualidade"])
            texto = (
                f"{op.rotulo}: **{resultado['valor']} {op.unidade}**.\n"
                f"Restrições fixas do provedor: {op.recorte_publico}\n"
                f"Parâmetros desta consulta: {html.escape(_json(argumentos))}.\n"
                f"Fonte: {op.fonte}.\n{aviso}."
            )
            resposta = _envelope(texto, "DADO_PARCIAL", "CONSULTAR", "consulta_confirmada",
                                 fonte=op.fonte, aviso=aviso)
            resposta["resultado_consulta"] = resultado
            return resposta

        if not historico and _documental_direto(pergunta):
            return None

        plano = self._planejar_interno(pergunta, historico)
        if plano.acao == "documental":
            return None
        return self._montar_proposta(plano)
