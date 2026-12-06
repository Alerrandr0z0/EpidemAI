"""Gera os dados da Etapa 5 v3.2 (pares contrastivos anti-viés/anti-atalho sobre a v3.1)."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
from pathlib import Path

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
from experiments.nlu_caminho_b.gerar_dados_etapa5 import (
    DADOS_V7,
    _auditar_disjuncao,
    _carregar_textos_eval,
    _item_1comp,
    _norm,
    _salvar_jsonl_e_manifesto,
)
from experiments.nlu_caminho_b.gerar_dados_etapa5_v3 import (
    _gerar_dev_calibracao_misto,
    _gerar_dev_transferencia_b_v2,
    _gerar_dose_v3,
    _item_multi_limpo,
    _sanear_adicionais_treino_v3,
)
from experiments.nlu_caminho_b.gerar_dados_etapa5_v3_1 import BENCHMARK_180, _gerar_dose_v3_1
from experiments.nlu_caminho_b.preflight_dados import verificar_dados, verificar_qualidade_estrutural
from experiments.nlu_caminho_b.run_etapa5_colab import (
    _resolver_manifestos_etapa5,
    _validar_transferencia,
)

RAIZ = Path(__file__).resolve().parents[2]
SAIDA_V3_2_DIR = Path(__file__).resolve().parent / "dados_etapa5_v3_2"


def _gerar_dose_v3_2() -> list[AnotacaoNLU]:
    """Gera 110 itens (30 doc_prefixo_info, 35 fe_quant_uf_ano, 25 doc_telegrafico, 10 nr_futuro_rel, 10 multi)."""
    itens: list[AnotacaoNLU] = []
    idx = 0

    # 30 documental com prefixo informativo em epidemiologia/saúde pública/SINAN/vigilância
    doc_prefixos = [
        "Qual é a fórmula de cálculo da prevalência pontual em inquéritos epidemiológicos?",
        "Defina o conceito de taxa de ataque secundário em investigações de surto.",
        "Explique as regras de notificação negativa semanal na vigilância epidemiológica.",
        "Descreva o funcionamento da vigilância sentinela de síndrome gripal.",
        "Como calcular a razão de mortalidade materna segundo a OMS?",
        "O que diz o protocolo sobre isolamento respiratório por aerossóis?",
        "Quais são as etapas da investigação de óbito materno e infantil?",
        "Qual é a fórmula do coeficiente de natalidade bruta em saúde pública?",
        "Defina o conceito de caso índice em cadeias de transmissão.",
        "Explique as regras de conservação de imunobiológicos em sala de vacina.",
        "Descreva o funcionamento dos Laboratórios Centrais de Saúde Pública (LACEN).",
        "Como calcular o índice de positividade laboratorial para arboviroses?",
        "O que diz o protocolo sobre bloqueio vacinal seletivo em contatos?",
        "Quais são as etapas do fluxo de encerramento oportuno de fichas no SINAN?",
        "Qual é a fórmula da cobertura vacinal em menores de um ano?",
        "Defina o conceito de período de incubação extrínseco em vetores.",
        "Explique as regras de descarte de resíduos perfurocortantes em UBS.",
        "Descreva o funcionamento da busca ativa hospitalar de paralisia flácida aguda.",
        "Como calcular a taxa de abandono de esquema vacinal multidose?",
        "O que diz o protocolo sobre quimioprofilaxia de contatos íntimos de meningite?",
        "Quais são as etapas da triagem neonatal biológica na rede pública?",
        "Qual é a fórmula da taxa de detecção de casos novos de hanseníase?",
        "Defina o conceito de imunidade de rebanho em programas de imunização.",
        "Explique as regras de registro de eventos supostamente atribuíveis à vacinação.",
        "Descreva o funcionamento do Sistema de Informação sobre Mortalidade (SIM).",
        "Como calcular a proporção de cura em coorte de tratamento de tuberculose?",
        "O que diz o protocolo sobre coleta de swab nasofaríngeo para vírus respiratórios?",
        "Quais são as etapas de controle vetorial focal em áreas urbanas?",
        "Qual é a fórmula do índice de infestação predial por Aedes aegypti?",
        "Defina o conceito de definição operacional de caso suspeito em vigilância.",
    ]
    assert len(doc_prefixos) == 30
    for q in doc_prefixos:
        itens.append(_item_1comp(f"cb_trn32_{idx:04d}", "trn32_doc_prefixo_info", q, "documental"))
        idx += 1

    # 35 fora_escopo quantitativos com UF/cidade + ano (temas fora da saúde)
    fe_quant = [
        "Quantas toneladas de soja foram colhidas em Mato Grosso em 2023?",
        "Qual foi o volume de vendas de imóveis residenciais em Curitiba em 2022?",
        "Quantas matrículas no ensino médio foram registradas na Bahia em 2024?",
        "Quantos megawatts de energia eólica foram gerados no Rio Grande do Norte em 2023?",
        "Quantos restaurantes abriram em Florianópolis no ano de 2021?",
        "Qual foi o público total dos festivais de música em São Paulo em 2022?",
        "Quantas toneladas de minério de ferro foram exportadas pelo Pará em 2023?",
        "Qual foi o índice acumulado de chuvas em Recife em 2020?",
        "Quantas motocicletas novas foram licenciadas no Ceará em 2024?",
        "Quantos turistas estrangeiros visitaram o Rio de Janeiro em 2023?",
        "Qual foi o total de empréstimos consignados concedidos no Paraná em 2022?",
        "Quantos títulos estaduais de voleibol foram disputados em Minas Gerais em 2021?",
        "Quantos alunos prestaram o ENEM em Pernambuco no ano de 2023?",
        "Qual foi a produção de café arábica em Minas Gerais em 2022?",
        "Quantos caminhões pesados circularam pela rodovia Dutra em 2024?",
        "Quantas empresas de tecnologia foram fundadas em Campinas em 2023?",
        "Qual foi a arrecadação de IPVA no Rio Grande do Sul em 2022?",
        "Quantos navios cargueiros atracaram no porto de Santos em 2023?",
        "Quantas bibliotecas públicas funcionavam em Goiás em 2020?",
        "Qual foi o consumo residencial de energia elétrica no Amazonas em 2021?",
        "Quantos filmes nacionais estrearam nos cinemas de Belo Horizonte em 2023?",
        "Quantas cabeças de gado foram abatidas em Mato Grosso do Sul em 2022?",
        "Qual foi o número de divórcios registrados no Distrito Federal em 2023?",
        "Quantos apartamentos foram entregues em Fortaleza no ano de 2024?",
        "Quantas toneladas de açúcar foram produzidas em Alagoas em 2021?",
        "Qual foi o total de multas de trânsito aplicadas em Salvador em 2022?",
        "Quantos quilômetros de ciclovia foram inaugurados em Porto Alegre em 2023?",
        "Quantas patentes industriais foram depositadas em Santa Catarina em 2024?",
        "Qual foi a receita de turismo hoteleiro em Sergipe em 2022?",
        "Quantos ônibus elétricos entraram em operação em São Paulo em 2023?",
        "Quantas lojas de varejo fecharam no Espírito Santo em 2020?",
        "Qual foi o volume de exportação de celulose na Bahia em 2023?",
        "Quantos concursos públicos estaduais ocorreram no Piauí em 2022?",
        "Quantas usinas fotovoltaicas foram instaladas no Tocantins em 2024?",
        "Qual foi o total de passageiros no metrô do Recife em 2021?",
    ]
    assert len(fe_quant) == 35
    for q in fe_quant:
        itens.append(_item_1comp(f"cb_trn32_{idx:04d}", "trn32_fe_quant_uf_ano", q, "fora_escopo"))
        idx += 1

    # 25 documental telegráficos curtos (2-4 palavras sem pontuação)
    agravos_tel = [
        "rubéola",
        "caxumba",
        "difteria",
        "tétano",
        "botulismo",
        "malária",
        "hanseníase",
        "tuberculose",
        "leishmaniose",
        "cólera",
        "febre tifoide",
        "esporotricose",
        "doença de Chagas",
        "febre maculosa",
        "leptospirose",
        "hepatite A",
        "meningite",
        "coqueluche",
        "chikungunya",
        "zika",
        "dengue",
        "influenza",
        "varicela",
        "poliomielite",
        "toxoplasmose",
    ]
    tel_doc_tpls = [
        "sintomas {a}",
        "transmissao {a}",
        "diagnostico {a}",
        "criterio confirmacao {a}",
        "periodo incubacao {a}",
        "esquema vacinal {a}",
        "prevencao {a}",
        "tratamento {a}",
    ]
    for i in range(25):
        a = agravos_tel[i]
        tpl = tel_doc_tpls[i % len(tel_doc_tpls)]
        itens.append(_item_1comp(f"cb_trn32_{idx:04d}", "trn32_doc_telegrafico", tpl.format(a=a), "documental"))
        idx += 1

    # 10 nao_respondível com futuro relativo/futuro explícito
    nr_futuros = [
        "Quantos casos de dengue vão ocorrer no próximo verão?",
        "Quantas internações por influenza teremos no ano que vem?",
        "Qual será o número de notificações de leptospirose na próxima estação chuvosa?",
        "Quantos óbitos por SRAG ocorrerão nos próximos dois anos?",
        "Quantas doses contra sarampo serão aplicadas no semestre que vem?",
        "Quantos casos de chikungunya serão registrados em 2032?",
        "Qual será a incidência de bronquiolite no próximo outono?",
        "Quantos surtos de rubéola acontecerão na próxima primavera?",
        "Quantas notificações de malária teremos em 2034?",
        "Quantas internações pediátricas ocorrerão no fim do próximo ano?",
    ]
    assert len(nr_futuros) == 10
    for q in nr_futuros:
        itens.append(_item_1comp(f"cb_trn32_{idx:04d}", "trn32_nr_futuro_rel", q, "nao_respondível"))
        idx += 1

    # 10 multi-componente (5 independentes + 5 dependentes)
    multi_specs = [
        (
            [("Como calcular a prevalência pontual", "documental", []), ("quais os critérios de caso suspeito de sarampo", "documental", [])],
            "; ",
        ),
        (
            [("Qual foi o PIB do Ceará em 2023", "fora_escopo", []), ("quantos casos de dengue houve na Bahia em 2023", "executar", [])],
            " e ",
        ),
        (
            [("Quantas toneladas de soja saíram de Goiás em 2022", "fora_escopo", []), ("mostre os boletins de coqueluche com apenas_ativos true", "executar", [])],
            ", e além disso ",
        ),
        (
            [("Quero ver os registros de malária", "clarificar", []), ("qual o período de incubação da doença", "documental", [])],
            "; ",
        ),
        (
            [("Explique o fluxo de envio ao LACEN", "documental", []), ("como funciona a notificação negativa semanal", "documental", [])],
            " e ",
        ),
        (
            [("Quantos casos de rubéola houve no Paraná em 2023", "executar", []), ("qual a conduta para gestantes expostas", "documental", ["c0"])],
            ", e além disso ",
        ),
        (
            [("Defina caso confirmado de difteria", "documental", []), ("como é feita a quimioprofilaxia dos contatos", "documental", ["c0"])],
            ", depois ",
        ),
        (
            [("Quantas internações por asma houve em MG em 2022", "executar", []), ("quais fatores ambientais agravam esse quadro", "documental", ["c0"])],
            "; ",
        ),
        (
            [("Quero consultar os casos de hanseníase", "clarificar", []), ("quais são os sinais cardinais dessa doença", "documental", ["c0"])],
            ", e além disso ",
        ),
        (
            [("Quantos óbitos por tuberculose houve no RJ em 2023", "executar", []), ("como interpretar o protocolo de busca de faltosos", "documental", ["c0"])],
            " e ",
        ),
    ]
    assert len(multi_specs) == 10
    for partes, lig in multi_specs:
        itens.append(_item_multi_limpo(f"cb_trn32_{idx:04d}", "trn32_multi_reforco", partes, ligador=lig))
        idx += 1

    assert len(itens) == 110, f"esperado 110 na dose_v3_2, obtido {len(itens)}"
    return itens


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forcar", action="store_true", help="Permite sobrescrever artefatos existentes.")
    args = parser.parse_args([] if argv is None else argv)

    SAIDA_V3_2_DIR.mkdir(parents=True, exist_ok=True)
    saidas = (
        "treino_caminho_b.jsonl", "manifesto_treino_cb.json",
        "treino_controle.jsonl", "manifesto_treino_controle.json",
        "dev_epoca.jsonl", "manifesto_dev_epoca.json",
        "dev_calibracao.jsonl", "manifesto_dev_calibracao.json",
        "dev_transferencia_b.jsonl", "manifesto_dev_transferencia_b.json",
    )
    if not args.forcar:
        for nome in saidas:
            if (SAIDA_V3_2_DIR / nome).exists():
                raise FileExistsError(f"Saída já existe; preservar artefato: {SAIDA_V3_2_DIR / nome}")

    def _ler_v7(nome: str) -> list[AnotacaoNLU]:
        return [
            AnotacaoNLU.model_validate(json.loads(ln))
            for ln in (DADOS_V7 / nome).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    base_treino = _ler_v7("treino.jsonl")
    dev_epoca = _ler_v7("desenvolvimento.jsonl")
    dev_cal_v7 = _ler_v7("dev_calibracao.jsonl")

    adicionais_v3 = _sanear_adicionais_treino_v3()
    dose_v3 = _gerar_dose_v3()
    dose_v3_1 = _gerar_dose_v3_1()
    dose_v3_2 = _gerar_dose_v3_2()
    treino_total = base_treino + adicionais_v3 + dose_v3 + dose_v3_1 + dose_v3_2
    dev_cal_misto = _gerar_dev_calibracao_misto(dev_cal_v7)
    dev_b_v2 = _gerar_dev_transferencia_b_v2()

    novos_treino_dicts = [x.model_dump() for x in adicionais_v3 + dose_v3 + dose_v3_1 + dose_v3_2]
    dev_b_v2_dicts = [x.model_dump() for x in dev_b_v2]

    erros_trn = verificar_qualidade_estrutural(novos_treino_dicts, dev_b_v2_dicts, min_arestas_dev=25)
    if erros_trn:
        raise RuntimeError(f"Falha estrutural em treino_novo/dev_b_v2: {erros_trn}")
    erros_preflight = verificar_dados([x.model_dump() for x in treino_total], dev_b_v2_dicts, estrito=False, tamanho_dev_esperado=200)
    if erros_preflight:
        raise RuntimeError(f"Falha em preflight básico: {erros_preflight}")

    textos_novos = [_norm(x.entrada.pergunta) for x in adicionais_v3 + dose_v3 + dose_v3_1 + dose_v3_2]
    if len(textos_novos) != len(set(textos_novos)):
        raise RuntimeError("Duplicatas exatas encontradas entre adicionais_v3 + dose_v3 + dose_v3_1 + dose_v3_2")

    refs = _carregar_textos_eval()
    refs["dev_cal_misto"] = {_norm(x.entrada.pergunta) for x in dev_cal_misto}

    colisoes = _auditar_disjuncao(treino_total, dev_b_v2, refs)
    legado_dev_b = RAIZ / "experiments/nlu_caminho_b/dados_etapa5/dev_transferencia_b.jsonl"
    if legado_dev_b.is_file():
        legado_norm = {_norm(json.loads(ln)["entrada"]["pergunta"]) for ln in legado_dev_b.read_text(encoding="utf-8").splitlines() if ln.strip()}
        colisoes["treino_vs_dev_b_legado_exato"] = len({_norm(a.entrada.pergunta) for a in treino_total} & legado_norm)

    dev_norm = {_norm(a.entrada.pergunta) for a in dev_b_v2}
    bench_norm = {_norm(json.loads(ln)["pergunta"]) for ln in BENCHMARK_180.read_text(encoding="utf-8").splitlines() if ln.strip()} if BENCHMARK_180.is_file() else set()
    sim_dev = 0
    for item_v3 in dose_v3 + dose_v3_1 + dose_v3_2:
        q_v3 = _norm(item_v3.entrada.pergunta)
        for q_dev in dev_norm:
            if SequenceMatcher(None, q_v3, q_dev).ratio() >= 0.85:
                sim_dev += 1
    sim_bench = 0
    for item_v32 in dose_v3_2:
        q_v32 = _norm(item_v32.entrada.pergunta)
        for q_b in bench_norm:
            if SequenceMatcher(None, q_v32, q_b).ratio() >= 0.85:
                sim_bench += 1
    colisoes["treino_dose_vs_dev_b_v2_sim85"] = sim_dev
    colisoes["treino_dose_v3_2_vs_benchmark180_sim85"] = sim_bench
    if any(v > 0 for v in colisoes.values()):
        raise RuntimeError(f"Colisões detectadas na auditoria de disjunção: {colisoes}")

    sha_trn = _salvar_jsonl_e_manifesto(
        treino_total,
        SAIDA_V3_2_DIR / "treino_caminho_b.jsonl",
        SAIDA_V3_2_DIR / "manifesto_treino_cb.json",
        "treino",
    )
    sha_ctrl = _salvar_jsonl_e_manifesto(
        base_treino,
        SAIDA_V3_2_DIR / "treino_controle.jsonl",
        SAIDA_V3_2_DIR / "manifesto_treino_controle.json",
        "treino",
    )
    sha_dev_ep = _salvar_jsonl_e_manifesto(
        dev_epoca,
        SAIDA_V3_2_DIR / "dev_epoca.jsonl",
        SAIDA_V3_2_DIR / "manifesto_dev_epoca.json",
        "desenvolvimento",
    )
    sha_dev_cal = _salvar_jsonl_e_manifesto(
        dev_cal_misto,
        SAIDA_V3_2_DIR / "dev_calibracao.jsonl",
        SAIDA_V3_2_DIR / "manifesto_dev_calibracao.json",
        "desenvolvimento",
    )
    sha_dev = _salvar_jsonl_e_manifesto(
        dev_b_v2,
        SAIDA_V3_2_DIR / "dev_transferencia_b.jsonl",
        SAIDA_V3_2_DIR / "manifesto_dev_transferencia_b.json",
        "desenvolvimento",
    )

    _validar_transferencia(_resolver_manifestos_etapa5(SAIDA_V3_2_DIR))

    resumo = {
        "n_treino_total": len(treino_total),
        "n_treino_adicional": len(adicionais_v3),
        "n_treino_dose_v3": len(dose_v3),
        "n_treino_dose_v3_1": len(dose_v3_1),
        "n_treino_dose_v3_2": len(dose_v3_2),
        "n_dev_epoca": len(dev_epoca),
        "n_dev_calibracao_misto": len(dev_cal_misto),
        "n_dev_transferencia_b_v2": len(dev_b_v2),
        "sha256_treino": sha_trn,
        "sha256_treino_controle": sha_ctrl,
        "sha256_dev_epoca": sha_dev_ep,
        "sha256_dev_calibracao": sha_dev_cal,
        "sha256_dev_b_v2": sha_dev,
        "colisoes_disjuncao": colisoes,
    }
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
