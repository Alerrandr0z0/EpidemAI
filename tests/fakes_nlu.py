"""Dublê explícito de segmentação independente; não simula qualidade do modelo."""

import re
from types import SimpleNamespace

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU


class ServicoComponentesIndependentes:
    """Cada oração delimitada por ?/; é executável, sem dependência ou omissão.

    A parametrização e as recusas de segurança continuam sendo produção.
    O histórico recebido é preservado integralmente, sem fabricar contexto.
    """

    def predizer(self, pergunta, historico):
        componentes = []
        for m in re.finditer(r"[^?;]*[?;]|[^?;]+$", pergunta):
            texto = m.group().strip()
            if not texto:
                continue
            inicio = m.start() + len(m.group()) - len(m.group().lstrip())
            componentes.append(dict(
                id=f"c{len(componentes)}",
                trecho=dict(fonte="pergunta", inicio=inicio,
                            fim=inicio + len(texto), texto=texto),
                decisao="executar", depende_de=[],
            ))
        anotacao = AnotacaoNLU(
            versao="1.0.0", id="fake", familia_id="fake",
            entrada=dict(pergunta=pergunta, historico=list(historico)),
            componentes=componentes, esclarecimento=None,
        )
        return SimpleNamespace(anotacao=anotacao, confianca=1., seletiva={})
