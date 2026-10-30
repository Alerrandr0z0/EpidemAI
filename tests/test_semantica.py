import numpy as np
import pytest
from epidemai.vocabulario import MetricaID, DimensaoID
from epidemai.semantica import ClassificadorSemanticoBiEncoder, ResultadoIntencaoSemantica


def test_classificador_semantico_reconhece_obitos_por_parafrase():
    """Verifica se 'quantos morreram' mapeia para OBITOS_TOTAIS sem depender de GLUE_WORDS."""
    classificador = ClassificadorSemanticoBiEncoder(carregar_modelo=False)

    def mock_encode(textos, **kwargs):
        arr = np.zeros((len(textos), 384), dtype=np.float32)
        for i, t in enumerate(textos):
            t_low = t.lower()
            if any(w in t_low for w in ["morre", "morte", "obito", "falece", "perderam a vida"]):
                arr[i, 0] = 1.0
            elif "vacina" in t_low:
                arr[i, 1] = 1.0
            elif "uti" in t_low:
                arr[i, 2] = 1.0
            else:
                arr[i, 3] = 1.0
            norm = np.linalg.norm(arr[i])
            if norm > 0:
                arr[i] /= norm
        return arr

    classificador._encoder_fn = mock_encode
    classificador.inicializar_matrizes()

    res = classificador.classificar_intencao("quantos morreram em 2023")
    assert res.metrica == MetricaID.OBITOS_TOTAIS
    assert not res.dominios_nao_suportados


def test_classificador_detecta_dominio_proibido_vacina():
    classificador = ClassificadorSemanticoBiEncoder(carregar_modelo=False)

    def mock_encode(textos, **kwargs):
        arr = np.zeros((len(textos), 384), dtype=np.float32)
        for i, t in enumerate(textos):
            t_low = t.lower()
            if "vacina" in t_low:
                arr[i, 1] = 1.0
            else:
                arr[i, 0] = 1.0
            norm = np.linalg.norm(arr[i])
            if norm > 0:
                arr[i] /= norm
        return arr

    classificador._encoder_fn = mock_encode
    classificador.inicializar_matrizes()

    dominios = classificador.detectar_dominios_nao_suportados("qual a taxa de vacina?")
    assert "vacina" in dominios


def test_classificador_reconhece_dimensao_etiologia():
    classificador = ClassificadorSemanticoBiEncoder(carregar_modelo=False)
    classificador._encoder_fn = lambda textos, **kw: np.ones((len(textos), 4), dtype=np.float32)
    classificador.inicializar_matrizes()

    res = classificador.classificar_intencao("Qual o principal agente etiológico?")
    assert res.dimensao == DimensaoID.CLASSI_FIN

