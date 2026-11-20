"""Propostas de leitura com confirmação explícita e assinada.

Tokens podem ser reapresentados durante o TTL: apenas leituras são suportadas.
Segredos efêmeros invalidam propostas após reinício. Não há estado de conversa.
"""

import base64
import hashlib
import html
import hmac
import json
import math
import re
import secrets
import time
import unicodedata

from epidemai.consultas_externas import (
    Catalogo,
    ConsultaExternaIndisponivel,
    Fechado,
    Primitivo,
    executar,
    planejar,
)

def _documental_direto(pergunta):
    """Reconhece só definições de uma palavra; não é classificador geral.

    Aceita «O que é X[?]» ou «Defina X[.]», com X alfabético Unicode.
    NFC é usado apenas na correspondência, sem alterar o payload original.
    """
    texto = unicodedata.normalize("NFC", pergunta).strip()
    match = re.fullmatch(r"(?:O que é (.+?)\??|Defina (.+?)\.?)", texto,
                         flags=re.IGNORECASE)
    return bool(match and (match[1] or match[2]).isalpha())


def _qualidade(op, qualidade):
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


def _json(valor):
    return json.dumps(valor, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _b64(valor):
    return base64.urlsafe_b64encode(valor).decode("ascii").rstrip("=")


def _decode(valor):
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


def _envelope(resposta, selo, rota, motivo, *, fonte=None, aviso=""):
    return {
        "resposta": resposta, "selo": selo,
        "fontes": [] if fonte is None else [
            {"n": 1, "citacao": fonte, "pagina": None, "trecho": aviso}
        ],
        "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": aviso},
        "rota": rota, "motivo": motivo,
    }


class ServicoConsultas:
    def __init__(self, catalogo: Catalogo, llm, *, client=None, segredo=None,
                 relogio=time.time):
        if segredo is not None and (not isinstance(segredo, bytes) or len(segredo) < 32):
            raise ValueError("segredo deve conter ao menos 32 bytes")
        self.catalogo = catalogo
        self.llm = llm
        self.client = client
        self._segredo = segredo if segredo is not None else secrets.token_bytes(32)
        self._relogio = relogio

    def _digest(self):
        return hashlib.sha256(_json(self.catalogo.model_dump()).encode()).hexdigest()

    def _agora(self):
        agora = self._relogio()
        if type(agora) not in (int, float) or not math.isfinite(agora):
            raise ValueError("relógio inválido")
        return agora

    def _assinar(self, operacao, argumentos):
        payload = _Confirmacao(operacao=operacao, args=argumentos,
                               digestcatalog=self._digest(), exp=self._agora() + 300)
        corpo = _b64(_json(payload.model_dump()).encode())
        assinatura = _b64(hmac.digest(self._segredo, corpo.encode(), "sha256"))
        token = corpo + "." + assinatura
        if len(token) > 8192:
            raise ValueError("proposta excede limite")
        return token, payload.exp

    def _validar(self, token):
        if type(token) is not str or not 0 < len(token) <= 8192:
            raise ValueError("token inválido")
        corpo, assinatura = token.split(".")
        esperado = hmac.digest(self._segredo, corpo.encode("ascii"), "sha256")
        if not hmac.compare_digest(_decode(assinatura), esperado):
            raise ValueError("assinatura inválida")
        payload = _Confirmacao.model_validate(json.loads(_decode(corpo)))
        agora = self._agora()
        if (type(payload.exp) not in (int, float) or not math.isfinite(payload.exp)
                or payload.exp <= agora or payload.exp > agora + 300
                or not hmac.compare_digest(payload.digestcatalog, self._digest())):
            raise ValueError("proposta inválida")
        op = next(op for op in self.catalogo.operacoes if op.id == payload.operacao)
        op.validar_argumentos(payload.args)
        return op, payload.args

    @staticmethod
    def _recusar(codigo, *, confirmacao=False):
        texto = ("Confirmação inválida ou expirada. Peça uma nova proposta."
                 if confirmacao else "Não foi possível concluir a consulta. Esclareça o pedido.")
        return _envelope(texto, "SEM_RESPOSTA", "CLARIFICAR", codigo)

    def responder(self, pergunta, historico, confirmacao=None) -> dict | None:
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

        plano = planejar(pergunta, historico, self.catalogo, self.llm)
        if plano.acao == "documental":
            return None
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
