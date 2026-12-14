"""Testes unitários offline do RoteadorHibridoNLU, fábrica NLU e ProvedorConsultasConfig."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from epidemai.aplicacao.contratos import DecisaoRoteamento
from epidemai.aplicacao.orquestrador_chat import ProvedorConsultasConfig
from epidemai.aplicacao.roteador_nlu import RoteadorHibridoNLU
from epidemai.consultas.contratos import AvaliacaoConsulta
from epidemai.core.config import Settings
from epidemai.nlu import fabrica
from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
)
from epidemai.nlu.servico import ResultadoNLU


def _resultado_nlu(
    pergunta: str,
    decisoes: list[str],
    *,
    aceito: bool = True,
    motivo_roteamento: str = "aceito",
    esclarecimento: str | None = None,
    confianca: float = 0.92,
) -> ResultadoNLU:
    entrada = EntradaNLU(pergunta=pergunta, historico=[])
    componentes = []
    if esclarecimento is None:
        pos = 0
        for idx, dec in enumerate(decisoes):
            fim = min(len(pergunta), pos + max(1, len(pergunta) // max(1, len(decisoes))))
            if idx == len(decisoes) - 1:
                fim = len(pergunta)
            componentes.append(
                ComponenteNLU(
                    id=f"c{idx}",
                    trecho=Trecho(
                        fonte="pergunta",
                        inicio=pos,
                        fim=fim,
                        texto=pergunta[pos:fim],
                    ),
                    decisao=dec,  # type: ignore[arg-type]
                    depende_de=[],
                )
            )
            pos = fim
    anotacao = AnotacaoNLU(
        versao="2.0.0",
        id="t1",
        familia_id="f1",
        entrada=entrada,
        componentes=componentes,
        esclarecimento=esclarecimento,
    )
    return ResultadoNLU(
        anotacao=anotacao,
        confianca=confianca,
        seletiva={
            "aceito_seletivo": aceito,
            "motivo_roteamento": motivo_roteamento,
        },
    )


@pytest.mark.parametrize(
    ("decisao", "modo_esperado", "rota_esperada", "motivo_esperado"),
    [
        ("documental", "rag", "RAG", None),
        ("executar", "consulta", "CONFIRMAR", None),
        ("fora_escopo", "resposta_direta", "FORA_ESCOPO", "out_of_scope"),
        ("nao_respondível", "resposta_direta", "NAO_RESPONDIVEL", "epistemic_unanswerable"),
        ("clarificar", "resposta_direta", "CLARIFICAR", "clarification_required"),
    ],
)
def test_roteador_cinco_classes_componente_unico(
    decisao: str,
    modo_esperado: str,
    rota_esperada: str,
    motivo_esperado: str | None,
) -> None:
    pergunta = "Quantos casos?"
    nlu = SimpleNamespace(predizer=lambda q, h: _resultado_nlu(q, [decisao]))
    roteador = RoteadorHibridoNLU(lambda: nlu)
    dec = roteador.decidir(pergunta, [{"role": "user", "content": "oi"}])
    assert isinstance(dec, DecisaoRoteamento)
    assert dec.modo == modo_esperado
    assert dec.telemetria_nlu is not None
    assert dec.telemetria_nlu["nlu_rota_final"] == rota_esperada
    if motivo_esperado is None:
        assert dec.resposta_direta is None
    else:
        assert dec.resposta_direta is not None
        assert dec.resposta_direta["rota"] == rota_esperada
        assert dec.resposta_direta["motivo"] == motivo_esperado
        assert dec.resposta_direta["selo"] == "SEM_RESPOSTA"


def test_roteador_clarificar_com_shadow_fora_catalogo_vira_nao_respondivel() -> None:
    pergunta = "Quantos casos de dengue em gestantes?"
    nlu = SimpleNamespace(predizer=lambda q, h: _resultado_nlu(q, ["clarificar"]))
    servico = SimpleNamespace(
        avaliar_consulta=lambda q, h=(): AvaliacaoConsulta(
            acao="nao_suportado",
            pronta=False,
            resposta={
                "resposta": "Escopo não suportado.",
                "selo": "SEM_RESPOSTA",
                "fontes": [],
                "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                "rota": "NAO_RESPONDIVEL",
                "motivo": "unsupported_by_catalog",
            },
        )
    )
    roteador = RoteadorHibridoNLU(
        lambda: nlu, provedor_consultas=SimpleNamespace(obter=lambda: servico)
    )
    dec = roteador.decidir(pergunta, [])
    assert dec.modo == "resposta_direta"
    assert dec.resposta_direta is not None
    assert dec.resposta_direta["rota"] == "NAO_RESPONDIVEL"
    assert dec.resposta_direta["motivo"] == "unsupported_by_catalog"


def test_roteador_clarificar_com_operacao_autossuficiente_vira_confirmar() -> None:
    pergunta = "Qual é a letalidade acumulada de SRAG em Mossoró?"
    nlu = SimpleNamespace(predizer=lambda q, h: _resultado_nlu(q, ["clarificar"]))
    servico = SimpleNamespace(
        avaliar_consulta=lambda q, h=(): AvaliacaoConsulta(
            acao="consultar",
            pronta=True,
            resposta={
                "resposta": "Confirmar consulta.",
                "selo": "SEM_RESPOSTA",
                "fontes": [],
                "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                "rota": "CONFIRMAR",
                "motivo": "confirmation_required",
            },
        )
    )
    roteador = RoteadorHibridoNLU(
        lambda: nlu, provedor_consultas=SimpleNamespace(obter=lambda: servico)
    )
    dec = roteador.decidir(pergunta, [])
    assert dec.modo == "consulta"
    assert dec.telemetria_nlu is not None
    assert dec.telemetria_nlu["nlu_rota_final"] == "CONFIRMAR"


def test_roteador_multi_componente_incremento_1() -> None:
    pergunta = "O que é dengue e qual o tratamento?"
    nlu_doc = SimpleNamespace(
        predizer=lambda q, h: _resultado_nlu(q, ["documental", "documental"])
    )
    assert RoteadorHibridoNLU(lambda: nlu_doc).decidir(pergunta, []).modo == "rag"

    nlu_fe = SimpleNamespace(
        predizer=lambda q, h: _resultado_nlu(q, ["executar", "fora_escopo"])
    )
    dec_fe = RoteadorHibridoNLU(lambda: nlu_fe).decidir(pergunta, [])
    assert dec_fe.modo == "resposta_direta"
    assert dec_fe.resposta_direta is not None
    assert dec_fe.resposta_direta["rota"] == "FORA_ESCOPO"

    nlu_nr = SimpleNamespace(
        predizer=lambda q, h: _resultado_nlu(q, ["documental", "nao_respondível"])
    )
    dec_nr = RoteadorHibridoNLU(lambda: nlu_nr).decidir(pergunta, [])
    assert dec_nr.modo == "resposta_direta"
    assert dec_nr.resposta_direta is not None
    assert dec_nr.resposta_direta["rota"] == "NAO_RESPONDIVEL"

    nlu_misto = SimpleNamespace(
        predizer=lambda q, h: _resultado_nlu(q, ["executar", "documental"])
    )
    dec_misto = RoteadorHibridoNLU(lambda: nlu_misto).decidir(pergunta, [])
    assert dec_misto.modo == "resposta_direta"
    assert dec_misto.resposta_direta is not None
    assert dec_misto.resposta_direta["rota"] == "CLARIFICAR"
    assert dec_misto.resposta_direta["motivo"] == "multi_component_requires_split"


def test_roteador_abstencao_seletiva_fail_closed() -> None:
    pergunta = "Quantos casos?"
    nlu_baixa = SimpleNamespace(
        predizer=lambda q, h: _resultado_nlu(
            q, ["executar"], aceito=False, motivo_roteamento="baixa_confianca", confianca=0.41
        )
    )
    dec = RoteadorHibridoNLU(lambda: nlu_baixa).decidir(pergunta, [])
    assert dec.modo == "resposta_direta"
    assert dec.resposta_direta is not None
    assert dec.resposta_direta["rota"] == "CLARIFICAR"
    assert dec.resposta_direta["motivo"] == "nlu_low_confidence"


def test_fabrica_nlu_carrega_limiares_e_politica_de_config(monkeypatch, tmp_path) -> None:
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"p")
    cfg_path = tmp_path / "nlu.json"
    cfg_path.write_text(
        json.dumps(
            {
                "limite": 384,
                "orcamento_tokens": 4096,
                "limiares": {
                    "bio": 0.5,
                    "decisao": 0.6,
                    "dependencia": 0.5,
                    "margem_dependencia": 0.05,
                },
                "politica_seletiva": {
                    "limiar_confianca": 0.8,
                    "max_componentes_aceitos": 3,
                    "acao_fallback": "clarificar",
                },
            }
        ),
        encoding="utf-8",
    )
    capturado: dict = {}

    class _ServicoFalso:
        def __init__(self, **kwargs):
            capturado.update(kwargs)

    import epidemai.nlu.servico as servico_mod

    monkeypatch.setattr(servico_mod, "ServicoNLU", _ServicoFalso)
    monkeypatch.setattr(fabrica, "_servicos", {})
    monkeypatch.setattr(
        fabrica,
        "settings",
        SimpleNamespace(
            nlu_checkpoint=ckpt,
            nlu_base="b",
            nlu_revisao="0" * 40,
            nlu_sha256="s",
            nlu_config=cfg_path,
            nlu_timeout=12,
            nlu_limiar_confianca=0.85,
        ),
    )
    fabrica.obter_servico_nlu()
    assert capturado["limiares"].decisao == 0.6
    assert capturado["politica"].limiar_confianca == 0.85
    assert capturado["politica"].max_componentes_aceitos == 3


def test_provedor_consultas_modo_encoder_zero_chamadas_llm(tmp_path) -> None:
    manifesto = tmp_path / "capacidades.json"
    manifesto.write_text('{"operacoes": []}', encoding="utf-8")
    chamadas_llm = 0

    def criar_llm(_cfg):
        nonlocal chamadas_llm
        chamadas_llm += 1
        return object()

    cfg = SimpleNamespace(
        capacidades_path=manifesto,
        planejador_modo="encoder",
        planejador_encoder_modelo="fastino/gliner2-multi-v1",
        embedding_model="hotchpotch/bekko-embedding-v1-a25m",
    )
    provedor = ProvedorConsultasConfig(lambda: cfg, criar_llm)
    servico = provedor.obter()
    assert chamadas_llm == 0
    assert servico.llm is None
    assert servico._planejador is not None


def test_settings_validacao_nlu_e_planejador() -> None:
    assert Settings().nlu_ativo is False
    assert Settings().nlu_multi_ativo is False
    assert Settings().planejador_modo == "llm"
    with pytest.raises(ValueError, match="planejador_modo inválido"):
        Settings(planejador_modo="invalido")
    with pytest.raises(ValueError, match="nlu_ativo=True"):
        Settings(planejador_modo="encoder", nlu_ativo=False)
    with pytest.raises(ValueError, match="nlu_limiar_confianca"):
        Settings(nlu_limiar_confianca=1.5)


def test_orquestrador_sempre_propoe_antes_de_executar() -> None:
    import httpx
    from epidemai.aplicacao.orquestrador_chat import OrquestradorChat
    from epidemai.consultas.catalogo import Catalogo
    from epidemai.consultas.orquestrador import ServicoConsultas
    from epidemai.consultas.planejador_encoder import PlanejadorEncoder

    cat = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "total",
                    "descricao": "Total de casos de SRAG em Mossoró.",
                    "recorte_publico": "Mossoró; sem gestação.",
                    "url": "http://127.0.0.1:9999/summary",
                    "parametros": {"ano": {"tipo": "inteiro", "nome_http": "years", "obrigatorio": False}},
                    "campo_resultado": "total",
                    "rotulo": "Total de casos",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                    "escopo_fixo_aceito": ["SRAG", "Mossoró", "casos"],
                }
            ]
        }
    )
    planejador = PlanejadorEncoder(
        cat,
        pareador=SimpleNamespace(selecionar=lambda q, c: c.operacoes[0]),
        extrator=SimpleNamespace(extrair=lambda q, r: []),
    )
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"total": 42})))
    servico = ServicoConsultas(cat, planejador=planejador, client=client)
    nlu = SimpleNamespace(predizer=lambda q, h: _resultado_nlu(q, ["executar"]))
    provedor = SimpleNamespace(obter=lambda: servico)
    pipe = SimpleNamespace(indice_ok=True, erro_indice=None)
    orq = OrquestradorChat(
        lambda: pipe,  # type: ignore[arg-type]
        provedor,  # type: ignore[arg-type]
        decisor=RoteadorHibridoNLU(lambda: nlu, provedor_consultas=provedor),
        decisor_ativo=lambda: True,
    )
    prep = orq.preparar("Quantos casos em 2024?", [], tem_imagem=False)
    resp = orq.responder(prep, "Quantos casos em 2024?", [])
    assert resp["rota"] == "CONFIRMAR"
    token = resp["proposta_consulta"]["token"]
    prep_conf = orq.preparar("Quantos casos em 2024?", [], tem_imagem=False, confirmacao_consulta=token)
    resp_conf = orq.responder(prep_conf, "Quantos casos em 2024?", [])
    assert resp_conf["rota"] == "CONSULTAR"
    assert resp_conf["motivo"] == "consulta_confirmada"
    assert resp_conf["resultado_consulta"]["valor"] == 42


def test_orquestrador_multi_pergunta_executa_subpedidos_combinados() -> None:
    import httpx
    from epidemai.aplicacao.orquestrador_chat import OrquestradorChat
    from epidemai.consultas.catalogo import Catalogo
    from epidemai.consultas.orquestrador import ServicoConsultas
    from epidemai.consultas.planejador_encoder import PlanejadorEncoder

    cat = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "total",
                    "descricao": "Total de casos de SRAG em Mossoró.",
                    "recorte_publico": "Mossoró; sem gestação.",
                    "url": "http://127.0.0.1:9999/summary",
                    "parametros": {
                        "ano": {"tipo": "inteiro", "nome_http": "years", "obrigatorio": False},
                        "bairro": {"tipo": "texto", "nome_http": "bairros", "enum": ["CENTRO"], "obrigatorio": False},
                        "sexo": {
                            "tipo": "texto",
                            "nome_http": "sexo",
                            "enum": ["F", "M"],
                            "aliases": {"F": ["mulheres"]},
                            "obrigatorio": False,
                        },
                    },
                    "campo_resultado": "total",
                    "rotulo": "Total de casos",
                    "unidade": "casos",
                    "fonte": "SRAGBack",
                    "escopo_fixo_aceito": ["SRAG", "Mossoró", "casos"],
                }
            ]
        }
    )
    q1 = "Quantos casos em mulheres em 2024?"
    q2 = "Quantos casos no bairro Centro?"
    pergunta = f"{q1} {q2}"

    def _predizer(q: str, _h: list[str]) -> ResultadoNLU:
        entrada = EntradaNLU(pergunta=q, historico=[])
        comps = [
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=len(q1), texto=q1),
                decisao="executar",
                depende_de=[],
            ),
            ComponenteNLU(
                id="c1",
                trecho=Trecho(fonte="pergunta", inicio=len(q1) + 1, fim=len(pergunta), texto=q2),
                decisao="clarificar",
                depende_de=[],
            ),
        ]
        return ResultadoNLU(
            anotacao=AnotacaoNLU(versao="2.0.0", id="m1", familia_id="fm", entrada=entrada, componentes=comps, esclarecimento=None),
            confianca=0.9,
            seletiva={"aceito_seletivo": True, "motivo_roteamento": "aceito"},
        )

    def _responder_http(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"total": 79 if "sexo=F" in str(req.url) else 85})

    planejador = PlanejadorEncoder(
        cat,
        pareador=SimpleNamespace(selecionar=lambda q, c: c.operacoes[0]),
        extrator=SimpleNamespace(extrair=lambda q, r: []),
    )
    servico = ServicoConsultas(cat, planejador=planejador, client=httpx.Client(transport=httpx.MockTransport(_responder_http)))
    provedor = SimpleNamespace(obter=lambda: servico)
    pipe = SimpleNamespace(indice_ok=True, erro_indice=None)
    orq = OrquestradorChat(
        lambda: pipe,  # type: ignore[arg-type]
        provedor,  # type: ignore[arg-type]
        decisor=RoteadorHibridoNLU(
            lambda: SimpleNamespace(predizer=_predizer),
            provedor_consultas=provedor,
            multi_ativo=lambda: True,
        ),
        decisor_ativo=lambda: True,
    )
    prep = orq.preparar(pergunta, [], tem_imagem=False)
    resp = orq.responder(prep, pergunta, [])
    assert resp["rota"] == "CONFIRMAR"
    assert len(prep.subpedidos) == 2
    assert resp["motivo"] == "confirmation_required"
    assert resp["proposta_consulta"]["operacao"] == "plano_composto"
    assert len(resp["proposta_consulta"]["passos"]) == 2


def test_roteador_guarda_pos_abstencao_cobre_absteve_modelo():
    provedor = SimpleNamespace(
        obter=lambda: SimpleNamespace(
            avaliar_consulta=lambda q, h=(): AvaliacaoConsulta(
                acao="nao_suportado",
                pronta=False,
                resposta={
                    "resposta": "Dado pessoal protegido.",
                    "rota": "NAO_RESPONDIVEL",
                    "selo": "NAO_RESPONDIVEL",
                    "motivo": "out_of_catalog",
                },
            )
        )
    )
    rot = RoteadorHibridoNLU(
        lambda: SimpleNamespace(
            predizer=lambda q, h: ResultadoNLU(
                anotacao=AnotacaoNLU(
                    versao="2.0.0",
                    id="abs1",
                    familia_id="fabs",
                    entrada=EntradaNLU(pergunta=q, historico=[]),
                    componentes=[],
                    esclarecimento="Esclareça o pedido.",
                ),
                confianca=0.0,
                seletiva={"aceito_seletivo": False, "motivo_roteamento": "absteve_modelo"},
            )
        ),
        provedor_consultas=provedor,
    )
    dec = rot.decidir("Informe o CPF dos pacientes", [])
    assert dec.resposta_direta is not None
    assert dec.resposta_direta["rota"] == "NAO_RESPONDIVEL"
    assert dec.modo == "resposta_direta"


def test_roteador_energia_ood_e_baixa_confianca_acionam_guarda_catalogo() -> None:
    pergunta = "Qual o gasto em farmácia particular com dengue em 2023?"
    nlu_ood = SimpleNamespace(
        predizer=lambda q, h: _resultado_nlu(
            q, ["executar"], aceito=False, motivo_roteamento="energia_ood", confianca=0.81
        )
    )
    servico = SimpleNamespace(
        avaliar_consulta=lambda q, h=(): AvaliacaoConsulta(
            acao="nao_suportado",
            pronta=False,
            resposta={
                "resposta": "Fora do catálogo.",
                "selo": "SEM_RESPOSTA",
                "fontes": [],
                "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                "rota": "NAO_RESPONDIVEL",
                "motivo": "unsupported_by_catalog",
            },
        )
    )
    dec_nr = RoteadorHibridoNLU(
        lambda: nlu_ood, provedor_consultas=SimpleNamespace(obter=lambda: servico)
    ).decidir(pergunta, [])
    assert dec_nr.modo == "resposta_direta"
    assert dec_nr.resposta_direta is not None
    assert dec_nr.resposta_direta["rota"] == "NAO_RESPONDIVEL"
    assert dec_nr.resposta_direta["motivo"] == "unsupported_by_catalog"

    dec_sem_cat = RoteadorHibridoNLU(lambda: nlu_ood).decidir(pergunta, [])
    assert dec_sem_cat.resposta_direta is not None
    assert dec_sem_cat.resposta_direta["rota"] == "CLARIFICAR"
    assert dec_sem_cat.resposta_direta["motivo"] == "nlu_ood_energy"
