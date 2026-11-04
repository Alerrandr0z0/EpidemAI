from dataclasses import replace


def test_retriever_transmite_configuracao_openvino(retriever, tmp_path):
    retriever.cfg = replace(
        retriever.cfg, openvino_latency_hint=True, openvino_cache_dir=tmp_path
    )
    motor = retriever._openvino()
    assert motor.latency_hint is True
    assert motor.cache_dir == tmp_path
