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
    ValorArgumento,
    executar,
    planejar,
)
from .contratos import AvaliacaoConsulta, ClienteChatConsulta, PlanejadorConsultas
from .escopo import _RE_ESCOPO_ACUMULADO, _norm as _norm_pergunta_sem_acentos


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
            partes.append(
                f"{rotulo} informado pela fonte: {html.escape(_json(qualidade[chave]), quote=False)}"
            )
    if "avisos" in qualidade:
        partes.append("Avisos da fonte: " + html.escape(_json(qualidade["avisos"]), quote=False))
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
    args: dict[str, ValorArgumento]
    digestcatalog: str
    exp: int | float


class _PassoPlano(Fechado):
    id: str
    titulo: str
    operacao: str
    args: dict[str, ValorArgumento]
    depende_de: list[str] = []
    binding_chave: str | None = None
    fonte_binding: str | None = None


class _ConfirmacaoComposta(Fechado):
    passos: list[_PassoPlano]
    digestcatalog: str
    exp: int | float


_MAX_FANOUT_EMPATE = 5


def _formatar_celula(valor: Any) -> str:
    if valor is None:
        return "—"
    if isinstance(valor, bool):
        return "Sim" if valor else "Não"
    if isinstance(valor, float):
        return f"{valor:.2f}".rstrip("0").rstrip(".")
    return html.escape(str(valor), quote=False)


def formatar_valor_resultado(op: Operacao, resultado: dict[str, Any]) -> str:
    """Renderiza deterministicamente qualquer tipo de resultado do contrato v2."""
    valor = resultado["valor"]
    tipo = resultado.get("tipo_resultado", op.tipo_resultado)
    if tipo in ("inteiro", "numero"):
        return f"{op.rotulo}: **{valor} {op.unidade}**."
    if tipo == "proporcao" and isinstance(valor, dict):
        pct = _formatar_celula(valor.get("percentual"))
        num = _formatar_celula(valor.get("numerador"))
        den = _formatar_celula(valor.get("denominador"))
        rot_num = valor.get("rotulo_numerador")
        detalhe = f" ({num} de {den} {op.unidade}" + (f" — {rot_num})" if rot_num else ")")
        return f"{op.rotulo}: **{pct}%**{detalhe}."
    if isinstance(valor, list):
        if not valor:
            return f"{op.rotulo}: nenhum registro encontrado para este recorte."
        chave = op.campo_chave or next(iter(valor[0].keys()), "item")
        col_val = op.campo_valor
        extras = [c for c in op.campos_exibicao if c not in (chave, col_val)]
        cols = [chave] + ([col_val] if col_val else []) + extras
        if not col_val and not extras:
            cols = list(valor[0].keys())[:6]
        linhas_exibir = valor[:25]
        cab = ["#" if tipo == "ranking" else None, *cols]
        cab_limpo = [c for c in cab if c is not None]
        md = [
            f"**{op.rotulo}** ({len(valor)} itens):",
            "",
            "| " + " | ".join(cab_limpo) + " |",
            "| " + " | ".join("---" for _ in cab_limpo) + " |",
        ]
        for idx, row in enumerate(linhas_exibir, 1):
            cels = ([str(idx)] if tipo == "ranking" else []) + [
                _formatar_celula(row.get(c)) for c in cols
            ]
            md.append("| " + " | ".join(cels) + " |")
        if len(valor) > len(linhas_exibir):
            md.append(f"\n*(Exibindo os primeiros {len(linhas_exibir)} de {len(valor)} itens.)*")
        return "\n".join(md)
    return f"{op.rotulo}: **{_formatar_celula(valor)} {op.unidade}**."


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
        auto_confirmar: bool = False,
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
        self._auto_confirmar = bool(auto_confirmar)

    def _digest(self) -> str:
        return hashlib.sha256(_json(self.catalogo.model_dump()).encode()).hexdigest()

    def _agora(self) -> int | float:
        agora = self._relogio()
        if type(agora) not in (int, float) or not math.isfinite(agora):
            raise ValueError("relógio inválido")
        return agora

    def _assinar(self, operacao: str, argumentos: dict[str, ValorArgumento]) -> tuple[str, int | float]:
        exp = self._agora() + 300
        payload = _Confirmacao(operacao=operacao, args=argumentos,
                               digestcatalog=self._digest(), exp=exp)
        corpo = _b64(_json(payload.model_dump()).encode())
        assinatura = _b64(hmac.digest(self._segredo, corpo.encode(), "sha256"))
        token = corpo + "." + assinatura
        if len(token) > 8192:
            raise ValueError("proposta excede limite")
        return token, exp

    def _assinar_composto(self, passos: list[_PassoPlano]) -> tuple[str, int | float]:
        exp = self._agora() + 300
        payload = _ConfirmacaoComposta(
            passos=passos,
            digestcatalog=self._digest(),
            exp=exp,
        )
        corpo = _b64(_json(payload.model_dump()).encode())
        assinatura = _b64(hmac.digest(self._segredo, corpo.encode(), "sha256"))
        token = corpo + "." + assinatura
        if len(token) > 8192:
            raise ValueError("proposta composta excede limite")
        return token, exp

    def _decodificar_confirmacao(self, token: str) -> dict[str, Any]:
        if type(token) is not str or not 0 < len(token) <= 8192:
            raise ValueError("token inválido")
        corpo, assinatura = token.split(".")
        esperado = hmac.digest(self._segredo, corpo.encode("ascii"), "sha256")
        if not hmac.compare_digest(_decode(assinatura), esperado):
            raise ValueError("assinatura inválida")
        bruto = json.loads(_decode(corpo))
        if not isinstance(bruto, dict):
            raise ValueError("payload inválido")
        return bruto

    def _validar(self, token: str) -> tuple[Operacao, dict[str, ValorArgumento]]:
        bruto = self._decodificar_confirmacao(token)
        payload = cast(_Confirmacao, _Confirmacao.model_validate(bruto))
        agora = self._agora()
        if (type(payload.exp) not in (int, float) or not math.isfinite(payload.exp)
                or payload.exp <= agora or payload.exp > agora + 300
                or not hmac.compare_digest(payload.digestcatalog, self._digest())):
            raise ValueError("proposta inválida")
        op = next(op for op in self.catalogo.operacoes if op.id == payload.operacao)
        op.validar_argumentos(payload.args)
        return op, dict(payload.args)

    def _validar_composto(self, token: str) -> list[_PassoPlano]:
        bruto = self._decodificar_confirmacao(token)
        payload = cast(_ConfirmacaoComposta, _ConfirmacaoComposta.model_validate(bruto))
        agora = self._agora()
        if (type(payload.exp) not in (int, float) or not math.isfinite(payload.exp)
                or payload.exp <= agora or payload.exp > agora + 300
                or not hmac.compare_digest(payload.digestcatalog, self._digest())
                or not payload.passos):
            raise ValueError("proposta composta inválida")
        for passo in payload.passos:
            op = next(op for op in self.catalogo.operacoes if op.id == passo.operacao)
            op.validar_argumentos(passo.args)
        return list(payload.passos)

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

    def _montar_proposta(self, plano: Any, *, permitir_auto: bool = True) -> dict[str, Any]:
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
        if permitir_auto and self._auto_confirmar:
            executada = self.responder("", (), confirmacao=token)
            if executada is not None:
                return executada
        texto = (
            f"Proposta de consulta. Fonte: {op.fonte}.\n"
            f"Operação: {op.id} — {op.descricao}.\n"
            f"Restrições fixas do provedor: {op.recorte_publico};\n"
            f"Parâmetros desta consulta: {html.escape(_json(plano.argumentos), quote=False)};\n"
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

    def planejar_subpedido(self, texto: str) -> Any:
        """Expõe o planejamento fechado de um subpedido sem efeitos colaterais."""
        return self._planejar_interno(texto, ())

    def _inferir_binding(
        self,
        op_filho: Operacao,
        args_filho: dict[str, ValorArgumento],
        depende_de: list[str],
        passos_por_id: dict[str, tuple[Operacao, _PassoPlano]],
    ) -> tuple[str | None, str | None]:
        for dep_id in reversed(depende_de):
            par = passos_por_id.get(dep_id)
            if par is None:
                continue
            op_pai, passo_pai = par
            if op_pai.tipo_resultado not in ("ranking", "distribuicao"):
                continue
            for p_nome, p_def in op_pai.parametros.items():
                if p_def.papel == "dimensao" and p_nome in passo_pai.args:
                    dim_val = str(passo_pai.args[p_nome])
                    if dim_val in op_filho.parametros and dim_val not in args_filho:
                        return dep_id, dim_val
        return None, None

    def propor_plano_composto(self, subpedidos_planejados: list[dict[str, Any]]) -> dict[str, Any]:
        """Monta (ou auto-executa) um plano multi-etapas assinado num único token HMAC."""
        if not subpedidos_planejados:
            return self._recusar("clarification_required")
        passos: list[_PassoPlano] = []
        passos_por_id: dict[str, tuple[Operacao, _PassoPlano]] = {}
        try:
            for item in subpedidos_planejados:
                op = next(o for o in self.catalogo.operacoes if o.id == item["operacao"])
                args = dict(item.get("argumentos", {}))
                op.validar_argumentos(args)
                depende_de = [str(d) for d in item.get("depende_de", ())]
                fonte_bind, chave_bind = self._inferir_binding(op, args, depende_de, passos_por_id)
                passo = _PassoPlano(
                    id=str(item["id"]),
                    titulo=str(item["titulo"]),
                    operacao=op.id,
                    args=args,
                    depende_de=depende_de,
                    binding_chave=chave_bind,
                    fonte_binding=fonte_bind,
                )
                passos.append(passo)
                passos_por_id[passo.id] = (op, passo)
            token, expira = self._assinar_composto(passos)
        except (ValueError, TypeError, StopIteration, OverflowError, KeyError):
            return self._recusar("contract_invalid")

        if self._auto_confirmar:
            return self._executar_confirmacao_composta(passos)

        primeira_op = passos_por_id[passos[0].id][0]
        resumo_passos = []
        passos_payload = []
        for idx, passo in enumerate(passos, 1):
            op = passos_por_id[passo.id][0]
            enc = (
                f" [usando resultado de {passo.fonte_binding} em `{passo.binding_chave}`]"
                if passo.fonte_binding and passo.binding_chave
                else ""
            )
            resumo_passos.append(
                f"{idx}. {passo.titulo} → `{op.id}` {html.escape(_json(passo.args), quote=False)}{enc}"
            )
            passos_payload.append(
                {
                    "id": passo.id,
                    "titulo": passo.titulo,
                    "operacao": op.id,
                    "descricao": op.descricao,
                    "argumentos": dict(passo.args),
                    "binding_chave": passo.binding_chave,
                    "fonte_binding": passo.fonte_binding,
                }
            )
        texto = (
            f"Proposta de consulta. Fonte: {primeira_op.fonte}.\n"
            f"Plano composto ({len(passos)} etapas):\n"
            + "\n".join(resumo_passos)
            + f"\nRestrições fixas do provedor: {primeira_op.recorte_publico};\n"
            "Confirme para executar todas as etapas acima em sequência."
        )
        resposta = _envelope(
            texto, "SEM_RESPOSTA", "CONFIRMAR", "confirmation_required", fonte=primeira_op.fonte
        )
        resposta["proposta_consulta"] = {
            "token": token,
            "operacao": "plano_composto",
            "descricao": f"Plano composto com {len(passos)} etapas encadeadas.",
            "argumentos": {f"etapa_{i}": p.operacao for i, p in enumerate(passos, 1)},
            "passos": passos_payload,
            "fonte": primeira_op.fonte,
            "rotulo": f"Consulta composta ({len(passos)} etapas)",
            "unidade": "etapas",
            "expira_em": expira,
            "recorte_publico": primeira_op.recorte_publico,
        }
        return resposta

    def _chaves_vencedoras(self, op_pai: Operacao, res_pai: dict[str, Any]) -> list[str]:
        itens = res_pai.get("valor")
        if not isinstance(itens, list) or not itens:
            return []
        campo_chave = op_pai.campo_chave or next(iter(itens[0].keys()), "chave")
        campo_val = op_pai.campo_valor
        chaves: list[str] = []
        val_top = itens[0].get(campo_val) if campo_val else None
        for row in itens:
            if campo_val is not None and row.get(campo_val) != val_top:
                break
            chave = row.get(campo_chave)
            if isinstance(chave, str) and chave not in chaves:
                chaves.append(chave)
            if len(chaves) >= _MAX_FANOUT_EMPATE:
                break
        return chaves

    def _executar_confirmacao_composta(self, passos: list[_PassoPlano]) -> dict[str, Any]:
        secoes: list[str] = []
        resultados_lista: list[dict[str, Any]] = []
        por_id: dict[str, tuple[Operacao, dict[str, Any]]] = {}
        ultimo_aviso = ""
        primeira_op = next(o for o in self.catalogo.operacoes if o.id == passos[0].operacao)

        for idx, passo in enumerate(passos, 1):
            op = next(o for o in self.catalogo.operacoes if o.id == passo.operacao)
            titulo = passo.titulo.strip().rstrip("?!.,;:") + "?"
            args_base = dict(passo.args)

            # Herda filtros escalares de pais não-ranking quando não colidem com alvo ou arg explícito.
            for dep_id in passo.depende_de:
                if dep_id == passo.fonte_binding or dep_id not in por_id:
                    continue
                _, res_dep = por_id[dep_id]
                for k, v in res_dep.get("argumentos", {}).items():
                    p_def = op.parametros.get(k)
                    if p_def is not None and p_def.papel != "alvo" and k not in args_base:
                        try:
                            p_def.validar_valor(v)
                            args_base[k] = v
                        except ValueError:
                            pass

            if passo.fonte_binding and passo.binding_chave and passo.fonte_binding in por_id:
                op_pai, res_pai = por_id[passo.fonte_binding]
                chaves = self._chaves_vencedoras(op_pai, res_pai)
                if not chaves:
                    secoes.append(f"**{idx}. {titulo}**\nNão houve itens retornados na etapa anterior para aplicar o recorte.")
                    continue
                sub_linhas: list[str] = []
                if len(chaves) > 1:
                    sub_linhas.append(
                        f"*Houve empate na etapa anterior ({', '.join(chaves)}); exibindo cada recorte:*"
                    )
                for chave_val in chaves:
                    args_run = dict(args_base)
                    param_bind = op.parametros[passo.binding_chave]
                    try:
                        param_bind.validar_valor(chave_val)
                    except ValueError:
                        sub_linhas.append(f"- **{chave_val}**: valor fora do vocabulário permitido pela etapa.")
                        continue
                    args_run[passo.binding_chave] = chave_val
                    try:
                        res = executar(op, args_run, client=self.client)
                    except ConsultaExternaIndisponivel as erro:
                        return self._recusar(erro.codigo)
                    resultados_lista.append(res)
                    por_id[passo.id] = (op, res)
                    ultimo_aviso = _qualidade(op, res["qualidade"])
                    linha_fmt = formatar_valor_resultado(op, res)
                    if len(chaves) > 1:
                        sub_linhas.append(f"- **{chave_val}:** {linha_fmt}")
                    else:
                        sub_linhas.append(f"*(Recorte herdado: {passo.binding_chave} = {chave_val})*\n{linha_fmt}")
                secoes.append(f"**{idx}. {titulo}**\n" + "\n".join(sub_linhas))
                continue

            try:
                res = executar(op, args_base, client=self.client)
            except ConsultaExternaIndisponivel as erro:
                return self._recusar(erro.codigo)
            resultados_lista.append(res)
            por_id[passo.id] = (op, res)
            ultimo_aviso = _qualidade(op, res["qualidade"])
            secoes.append(f"**{idx}. {titulo}**\n{formatar_valor_resultado(op, res)}")

        rodape = (
            f"\n\n---\nFonte: {primeira_op.fonte}.\n"
            f"Restrições fixas do provedor: {primeira_op.recorte_publico}\n"
            + (f"{ultimo_aviso}." if ultimo_aviso else "")
        )
        resposta = _envelope(
            "\n\n".join(secoes) + rodape,
            "DADO_PARCIAL",
            "CONSULTAR",
            "consulta_confirmada",
            fonte=primeira_op.fonte,
            aviso=ultimo_aviso,
        )
        resposta["resultados_consultas"] = resultados_lista
        if resultados_lista:
            resposta["resultado_consulta"] = resultados_lista[0]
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
            op_escolhida = next(
                (o for o in self.catalogo.operacoes if o.id == getattr(plano, "operacao", None)),
                None,
            )
            eh_estrutural = op_escolhida is not None and op_escolhida.tipo_resultado not in (
                "inteiro",
                "numero",
            )
            p_norm = _norm_pergunta_sem_acentos(pergunta)
            metrica_explicita = op_escolhida is not None and any(
                _norm_pergunta_sem_acentos(m) and _norm_pergunta_sem_acentos(m) in p_norm
                for m in op_escolhida.metricas_suportadas
            )
            pronta = (
                bool(getattr(plano, "argumentos", None))
                or eh_estrutural
                or (metrica_explicita and op_escolhida is not None and "ano" in op_escolhida.parametros and not op_escolhida.parametros["ano"].obrigatorio)
                or bool(_RE_ESCOPO_ACUMULADO.search(p_norm))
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
                bruto_conf = self._decodificar_confirmacao(confirmacao)
                eh_composta = "passos" in bruto_conf
            except (ValueError, TypeError, StopIteration, OverflowError):
                return self._recusar("confirmation_invalid", confirmacao=True)
            if eh_composta:
                try:
                    passos = self._validar_composto(confirmacao)
                except (ValueError, TypeError, StopIteration, OverflowError):
                    return self._recusar("confirmation_invalid", confirmacao=True)
                return self._executar_confirmacao_composta(passos)
            try:
                op, argumentos = self._validar(confirmacao)
            except (ValueError, TypeError, StopIteration, OverflowError):
                return self._recusar("confirmation_invalid", confirmacao=True)
            try:
                resultado = executar(op, argumentos, client=self.client)
            except ConsultaExternaIndisponivel as erro:
                return self._recusar(erro.codigo)
            aviso = _qualidade(op, resultado["qualidade"])
            corpo_valor = formatar_valor_resultado(op, resultado)
            texto = (
                f"{corpo_valor}\n"
                f"Restrições fixas do provedor: {op.recorte_publico}\n"
                f"Parâmetros desta consulta: {html.escape(_json(argumentos), quote=False)}.\n"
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
