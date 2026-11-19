"""Prepara entradas para uma primeira leitura sem alvos de anotação."""

import hashlib
import hmac

from epidemai.nlu.contrato_nlu_unificado import validar_anotacao


def montar_revisao_cega(anotacoes: list, *, chave: bytes) -> tuple[list[dict], dict[str, str]]:
    """Retorna os casos sem rótulos e o mapa privado para conciliação posterior."""
    if not isinstance(chave, bytes) or len(chave) < 32:
        raise ValueError("chave privada precisa ter ao menos 32 bytes")
    casos, mapa = [], {}
    for item in anotacoes:
        anotacao = validar_anotacao(item)
        id_cego = "caso-" + hmac.new(chave, anotacao.id.encode(), hashlib.sha256).hexdigest()[:24]
        if id_cego in mapa or anotacao.id in mapa.values():
            raise ValueError("identificador duplicado")
        mapa[id_cego] = anotacao.id
        casos.append({"id_cego": id_cego, "pergunta": anotacao.entrada.pergunta,
                      "historico": anotacao.entrada.historico})
    casos.sort(key=lambda caso: caso["id_cego"])
    return casos, mapa
