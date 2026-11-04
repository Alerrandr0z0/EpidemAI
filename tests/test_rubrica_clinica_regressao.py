import importlib.util
from pathlib import Path


def test_vacinacao_exige_cada_grupo_clinico():
    raiz = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("avaliacao_regressao", raiz / "experiments/avaliar_evidencia.py")
    import sys
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    spec.loader.exec_module(modulo)
    casos = modulo.carregar_anotacoes(raiz / "data/avaliacao_evidencia_v1.json")["casos"]
    for caso in casos:
        if "vacina" in caso.pergunta and "influenza" in caso.pergunta:
            contexto = "Crianças na faixa etária de 6 meses a menores de 6 anos. Idosos."
            resultado = modulo.avaliar_contexto(contexto, caso.spans)
            assert not resultado["completo"]


def test_prazo_irrelevante_nao_satisfaz_definicao_pos_covid():
    raiz = Path(__file__).resolve().parents[1]
    import json
    dados = json.loads((raiz / "data/avaliacao_evidencia_v1.json").read_text())
    caso = next(c for c in dados["casos"] if "pós-covid" in c["pergunta"])
    grupos = caso["spans"]
    assert "4 semanas" not in grupos


def test_rubrica_modificada_tem_versao_explicita():
    import json
    caminho = Path(__file__).resolve().parents[1] / "data/avaliacao_evidencia_v1.json"
    assert json.loads(caminho.read_text(encoding="utf-8"))["rubrica_version"] == "1.1"
