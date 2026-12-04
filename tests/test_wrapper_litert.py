"""
CONTRATO DO WRAPPER, SEM O MOTOR
================================

`_dividir` decide a composição do prompt, e é o ponto onde um erro passaria
invisível: mandar o histórico **e** a última mensagem duplica a pergunta no
template, muda o prefill e muda o texto — sem erro, sem exceção. Estes testes
pegam isso sem carregar o modelo (a função é pura).

O que NÃO está aqui: a prova byte-a-byte contra o servidor, que precisa do
motor e roda em `experiments/exp_wrapper_bitex.py`.
"""
from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

import pytest

_RAIZ = Path(__file__).resolve().parents[1]
_ESPEC = _RAIZ / "src" / "epidemai" / "http" / "wrapper_litert.py"


def _carregar():
    """Importa o módulo sem puxar o venv de runtime inteiro.

    O wrapper roda em `llm/lrt`, onde a `litert_lm` existe e o FastAPI não
    existe; ele importa `litert_lm` no topo. Aqui só queremos a função pura,
    então um `litert_lm` falso satisfaz o import.
    """
    if not _ESPEC.exists():
        pytest.skip("wrapper_litert.py ainda não existe")
    sys_mod = __import__("sys")
    tem = "litert_lm" in sys_mod.modules
    if not tem:
        falso = type(sys_mod)("litert_lm")
        falso.LogSeverity = type("LogSeverity", (), {"ERROR": "ERROR"})
        sys_mod.modules["litert_lm"] = falso
    spec = importlib.util.spec_from_file_location("wrapper_litert", _ESPEC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_mod = _carregar()


class TestConfig:
    def test_imagem_e_habilitada_por_padrao(self):
        """O default é com visão; `--sem-midia` é a exceção explícita."""
        assert _mod.Handler.midia is True


class TestDividir:
    def test_prompt_de_um_turno_vira_so_texto(self):
        m = [{"role": "system", "content": "instruções"},
             {"role": "user", "content": "Contexto:\nX\n\nPergunta: p"}]
        hist, ultima = _mod._dividir(m)
        assert hist == [{"role": "system", "content": "instruções"}]
        assert ultima == "Contexto:\nX\n\nPergunta: p"

    def test_historico_fica_no_preface(self):
        m = [{"role": "system", "content": "S"},
             {"role": "user", "content": "q1"},
             {"role": "assistant", "content": "r1"},
             {"role": "user", "content": "q2"}]
        hist, ultima = _mod._dividir(m)
        assert [x["role"] for x in hist] == ["system", "user", "assistant"]
        assert ultima == "q2"

    def test_a_pergunta_so_aparece_uma_vez(self):
        """A regressão que motivou o teste: duplicar a última mensagem faz o
        template repetir a pergunta e o texto sai diferente, em silêncio."""
        m = [{"role": "system", "content": "S"},
             {"role": "user", "content": "PERGUNTA"}]
        hist, ultima = _mod._dividir(m)
        everything = [x["content"] for x in hist] + [ultima]
        assert everything.count("PERGUNTA") == 1

    def test_prompt_vazio_reprova(self):
        with pytest.raises(ValueError):
            _mod._dividir([])

    def test_prompt_sem_usuario_no_fim_reprova(self):
        with pytest.raises(ValueError):
            _mod._dividir([{"role": "system", "content": "S"},
                           {"role": "assistant", "content": "r"}])

    def test_assistente_no_fim_reprova(self):
        """Só o `user` final é mensagem nova. Isso **não** é preciosismo: é o
        contrato de `montar_mensagens`, que sempre termina a lista com a
        pergunta do usuário e mantém o histórico em pares user/assistant.
        Se algum dia um `user` aparecer no meio do preface, o prompt não é o
        que o servidor renderiza e o texto muda — daí reprovar.
        """
        with pytest.raises(ValueError):
            _mod._dividir([{"role": "system", "content": "S"},
                           {"role": "assistant", "content": "r"}])

    def test_usuario_no_meio_do_preface_e_legitimo(self):
        """Um turno anterior pode ter CONTRIBUTO com `user` no meio: é o
        histórico normal de uma conversa (q1, r1, q2) e precisa passar inteiro
        para o preface, senão a linha da conversa se perde."""
        m = [{"role": "system", "content": "S"},
             {"role": "user", "content": "q1"},
             {"role": "assistant", "content": "r1"},
             {"role": "user", "content": "q2"}]
        hist, ultima = _mod._dividir(m)
        # o prefixo vai até a ÚLTIMA mensagem antes da nova, ou seja o
        # `assistant` do turno anterior: a conversa inteira entra no preface,
        # nada se perde.
        assert [x["role"] for x in hist] == ["system", "user", "assistant"]
        assert [x["content"] for x in hist] == ["S", "q1", "r1"]
        assert ultima == "q2"


def _trabalho(fn=None, erro=None, meta=None) -> dict:
    return {"fn": fn or (lambda m, t: None),
            "erro": erro or (lambda e: None),
            "meta": meta if meta is not None else {}}


def _rodar_em_thread(fila, timeout=5.0):
    t = threading.Thread(target=fila.rodar, args=(object(),), daemon=True)
    t.start()
    t.join(timeout=timeout)
    assert not t.is_alive(), "a fila não terminou no prazo (sentinel None)"


class TestFilaAdmissao:
    """Admissão da fila (§62.27) sem motor: profundidade, timeout e o contrato
    que importa para o 503 — `pedir` decide SÍNCRONO, antes do primeiro byte."""

    def test_aceita_ate_o_limite_e_recusa_depois(self):
        f = _mod.Fila(max_espera=2, timeout_s=999)
        f.pedir(_trabalho())
        f.pedir(_trabalho())
        with pytest.raises(_mod.FilaRecusada):
            f.pedir(_trabalho())

    def test_recusa_e_imediata_nao_espera_slot(self):
        """Recusa é decisão, não bloqueio: volta na hora, com a fila cheia."""
        f = _mod.Fila(max_espera=1, timeout_s=999)
        f.pedir(_trabalho())
        t0 = time.perf_counter()
        with pytest.raises(_mod.FilaRecusada):
            f.pedir(_trabalho())
        assert time.perf_counter() - t0 < 0.1

    def test_expirado_na_fila_nao_roda_o_motor(self):
        f = _mod.Fila(max_espera=4, timeout_s=-1)   # qualquer espera expira
        rodados, erros = [], []
        f.pedir(_trabalho(fn=lambda m, t: rodados.append(1), erro=erros.append))
        f.pedir(None)
        _rodar_em_thread(f)
        assert rodados == []
        assert len(erros) == 1 and isinstance(erros[0], _mod.FilaRecusada)
        assert "timeout" in str(erros[0])

    def test_fluxo_normal_roda_e_registra_a_forma(self, tmp_path):
        f = _mod.Fila(max_espera=4, timeout_s=999,
                      meta_log=tmp_path / "meta.jsonl")
        visto = []

        def fn(motor, t):
            visto.append("ok")
            t["meta"]["chars"] = 7

        f.pedir(_trabalho(fn=fn, meta={"n_msgs": 3, "prompt_chars": 120}))
        f.pedir(None)
        _rodar_em_thread(f)
        assert visto == ["ok"]
        (linha,) = [json.loads(ln) for ln in
                    (tmp_path / "meta.jsonl").read_text().splitlines()]
        assert linha["n_msgs"] == 3 and linha["chars"] == 7
        assert linha["espera_s"] >= 0 and linha["motor_s"] >= 0
        assert "recusado" not in linha

    def test_recusa_tambem_fica_no_log(self, tmp_path):
        f = _mod.Fila(max_espera=1, timeout_s=999,
                      meta_log=tmp_path / "meta.jsonl")
        f.pedir(_trabalho(meta={"n_msgs": 1}))
        with pytest.raises(_mod.FilaRecusada):
            f.pedir(_trabalho(meta={"n_msgs": 1}))
        (linha,) = [json.loads(ln) for ln in
                    (tmp_path / "meta.jsonl").read_text().splitlines()]
        assert linha["recusado"] == "cheia" and linha["esperando"] == 1

    def test_o_slot_e_sempre_devolvido(self):
        """Depois de rodar (ou expirar) um item, a fila aceita de novo — sem
        isso a admissão vira rejeição permanente após N requests."""
        f = _mod.Fila(max_espera=1, timeout_s=999)
        f.pedir(_trabalho())
        f.pedir(None)
        _rodar_em_thread(f)
        f.pedir(_trabalho())     # não levanta: o slot voltou
        assert f._esperando == 1


class TestAbandono:
    """Desconexão no meio do stream (§ revisão 2026-10-20). Sem ela, o
    trabalho continuava gerando para uma fila sem consumidor até o fim do
    teto (até 700 tok) e o request seguinte esperava atrás dele.

    Sem motor: um `Motor` falso cujo stream aguarda um evento entre pedaços
    — o que torna a corrida entre `throw` e o trabalho determinística: o
    handler marca o abandono enquanto o motor está parado no evento, então
    o PRÓXIMO pedaço é o primeiro a ver a marca.
    """

    def _fabricar(self, tmp_path):
        seguir = threading.Event()
        cancelamentos = []

        class MotorFalso:
            def abandonar(self):
                cancelamentos.append(1)

            def stream(self, mensagens, max_tokens, temperature):
                for i in range(6):
                    yield f"pedaço{i}"
                    if i == 0:
                        seguir.wait(2.0)   # trabalho fica parado aqui

        f = _mod.Fila(max_espera=4, timeout_s=999,
                      meta_log=tmp_path / "meta.jsonl")
        h = object.__new__(_mod.Handler)   # sem HTTP; só precisamos de `fila`
        h.fila = f
        return h, MotorFalso(), seguir, cancelamentos

    def test_throw_marca_e_o_trabalho_para_antes_do_fim(self, tmp_path):
        h, motor, seguir, cancelamentos = self._fabricar(tmp_path)
        f = h.fila
        rodar = threading.Thread(target=f.rodar, args=(motor,), daemon=True)
        rodar.start()
        try:
            fluxo = h._gerar_stream(
                [{"role": "user", "content": "q"}], 700, 0.1)
            primeiro = next(fluxo)      # já pediu; o trabalho guarda pedaço0
            assert primeiro == "pedaço0"
            # handler perde o cliente → throw no meio do consumo
            with pytest.raises(StopIteration):
                fluxo.throw(_mod.Abandonado)
            seguir.set()                # solta o trabalho no próximo pedaço
            f.pedir(None)               # sentinela: a fila encerra depois
            rodar.join(timeout=10.0)
            assert not rodar.is_alive()
            (registro,) = [json.loads(ln) for ln in
                           (tmp_path / "meta.jsonl").read_text().splitlines()]
            assert registro.get("abandonado") is True
            # parou ANTES de gerar os 6 pedaços (só o primeiro saiu)
            assert registro["chars"] == len("pedaço0")
            # o mecânico de cancelamento foi acionado ANTES de sair do laço
            assert cancelamentos == [1]
        finally:
            seguir.set()                # nunca deixar pendurado
            f.pedir(None)

    def test_sem_throw_o_fluxo_nao_muda(self, tmp_path):
        """Caracterização do legado: o consumo integral continua íntegro —
        o mecanismo novo não perturba o caminho feliz."""
        h, motor, seguir, cancelamentos = self._fabricar(tmp_path)
        f = h.fila
        rodar = threading.Thread(target=f.rodar, args=(motor,), daemon=True)
        rodar.start()
        try:
            fluxo = h._gerar_stream(
                [{"role": "user", "content": "q"}], 700, 0.1)
            primeiro = next(fluxo)
            assert primeiro == "pedaço0"
            seguir.set()                # sem throw: deixa o motor fluir
            texto = primeiro + "".join(fluxo)
            assert texto == "pedaço0pedaço1pedaço2pedaço3pedaço4pedaço5"
            rodar.join(timeout=10.0)
            (registro,) = [json.loads(ln) for ln in
                           (tmp_path / "meta.jsonl").read_text().splitlines()]
            assert registro.get("abandonado") is None
        finally:
            seguir.set()
            f.pedir(None)


# 1x1 PNG transparente; só a magic importa para a validação.
_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\x0f"
    b"\x00\x01\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _b64(bruto: bytes) -> str:
    import base64
    return base64.b64encode(bruto).decode()


def _msg_midia(partes: list) -> list[dict]:
    return [{"role": "system", "content": "S"},
            {"role": "user", "content": partes}]


class TestMidia:
    """`_dividir` decide o formato que chega à lib: string no texto puro,
    mapping com partes quando há mídia. Erros de formato precisam ser 400
    antes do primeiro byte, não 500 no meio do stream."""

    def test_imagem_vira_blob_base64(self):
        png = _b64(_PNG)
        hist, ultima = _mod._dividir(_msg_midia([
            {"type": "text", "text": "o que é isto?"},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{png}"}},
        ]))
        assert hist == [{"role": "system", "content": "S"}]
        assert ultima == {"role": "user", "content": [
            {"type": "text", "text": "o que é isto?"},
            {"type": "image", "blob": png},
        ]}

    def test_audio_reprovado(self):
        """Áudio saiu do escopo e não pode ser aceito por engano."""
        with pytest.raises(ValueError, match="não é suportado"):
            _mod._dividir(_msg_midia([
                {"type": "text", "text": "descreva"},
                {"type": "input_audio",
                 "input_audio": {"data": "QUJD", "format": "wav"}},
            ]))

    def test_texto_puro_continua_string(self):
        """O caminho protegido pelo teste byte-a-byte não pode virar lista."""
        _, ultima = _mod._dividir([
            {"role": "system", "content": "S"},
            {"role": "user", "content": "q"},
        ])
        assert ultima == "q"

    def test_lista_so_com_texto_volta_a_string(self):
        _, ultima = _mod._dividir(_msg_midia([
            {"type": "text", "text": "q"},
        ]))
        assert ultima == "q"

    def test_midia_sem_texto_reprova(self):
        with pytest.raises(ValueError, match="pergunta textual"):
            _mod._dividir(_msg_midia([
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{_b64(_PNG)}"}},
            ]))

    def test_midia_no_historico_reprova(self):
        with pytest.raises(ValueError, match="última mensagem"):
            _mod._dividir([
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{_b64(_PNG)}"}},
                ]},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": "q"},
            ])

    def test_duas_imagens_reprovam(self):
        parte = {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{_b64(_PNG)}"}}
        with pytest.raises(ValueError, match="uma imagem"):
            _mod._dividir(_msg_midia([
                {"type": "text", "text": "q"}, parte, parte,
            ]))

    def test_media_type_nao_bate_com_a_magic_reprova(self):
        with pytest.raises(ValueError, match="não bate"):
            _mod._dividir(_msg_midia([
                {"type": "text", "text": "q"},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{_b64(_PNG)}"}},
            ]))

    def test_base64_invalido_reprova(self):
        with pytest.raises(ValueError, match="base64 inválido"):
            _mod._dividir(_msg_midia([
                {"type": "text", "text": "q"},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,%%%"}},
            ]))

    def test_contar_imagens_e_meta_nao_guardam_conteudo(self):
        png = _b64(_PNG)
        msgs = _msg_midia([
            {"type": "text", "text": "q"},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{png}"}},
        ])
        assert _mod._contar_imagens(msgs) == 1
        meta = _mod._meta(msgs, 700, True)
        assert meta["n_imagens"] == 1
        assert "n_audios" not in meta
        assert meta["prompt_chars"] == len("S") + 1
        assert png not in json.dumps(meta)