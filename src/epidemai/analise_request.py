"""Reuso privado, explícito e limitado à vida de uma composição."""
from copy import deepcopy


class _AnaliseRequest:
    def __init__(self):
        self._lexicais = {}
        self._mesclas = {}
        self._contextos = {}

    def parametros(self, texto, permitir_elipse=False):
        from .parametrizacao import parametrizar_span
        chave = (texto, permitir_elipse)
        if chave not in self._lexicais:
            self._lexicais[chave] = parametrizar_span(texto, permitir_elipse=permitir_elipse)
        return deepcopy(self._lexicais[chave])

    @staticmethod
    def chave_historico(historico):
        return tuple((m.get("role"), m.get("content", "")) for m in historico or [])

    def resolver(self, texto):
        from .resolvedor import _resolver_de_parametros
        return _resolver_de_parametros(self.parametros(texto))

    def mesclar(self, texto, historico):
        from .estado_conversacional import _resolver_turno
        chave = (texto, self.chave_historico(historico))
        if chave not in self._mesclas:
            self._mesclas[chave] = _resolver_turno(texto, historico, self)
        return deepcopy(self._mesclas[chave])

    def contexto(self, historico):
        from .estado_conversacional import _extrair_contexto
        chave = self.chave_historico(historico)
        if chave not in self._contextos:
            self._contextos[chave] = _extrair_contexto(historico, self)
        return deepcopy(self._contextos[chave])
