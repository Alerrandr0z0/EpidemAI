"""Criação lazy do serviço NLU, independente da composição de consultas."""
import json
import threading
from typing import Any

from ..core.config import settings
from .contrato_nlu_unificado import decisoes_para_versao


CONFIG_V8 = {
    "versao_contrato": "2.0.0",
    "classes_decisao": list(decisoes_para_versao("2.0.0")),
    "limite": 384,
    "orcamento_tokens": 4096,
    "cabecas_v5": True,
    "cabecas_v6": True,
    "cabecas_v7": True,
    "usar_crf": True,
    "decodificacao_dag": True,
    "decodificacao_global_dag": True,
}
_lock = threading.Lock()
_servicos: dict[tuple, Any] = {}


def obter_servico_nlu():
    """Singleton por configuração; carregar somente sob demanda e offline."""
    cfg = settings
    config = json.loads(cfg.nlu_config.read_text()) if cfg.nlu_config else dict(CONFIG_V8)
    limiar_override = getattr(cfg, "nlu_limiar_confianca", None)
    ov_xml = getattr(cfg, "nlu_openvino_xml", None)
    chave = (
        str(cfg.nlu_checkpoint),
        str(ov_xml) if ov_xml is not None else None,
        cfg.nlu_base,
        cfg.nlu_revisao,
        cfg.nlu_sha256,
        cfg.nlu_timeout,
        json.dumps(config, sort_keys=True),
        limiar_override,
    )
    with _lock:
        if chave not in _servicos:
            from .servico import ServicoNLU

            kwargs: dict[str, Any] = {
                "checkpoint": cfg.nlu_checkpoint,
                "base": cfg.nlu_base,
                "revisao": cfg.nlu_revisao,
                "config": config,
                "sha256_checkpoint": cfg.nlu_sha256,
                "timeout": cfg.nlu_timeout,
            }
            if ov_xml is not None:
                kwargs["openvino_xml"] = ov_xml
            if isinstance(config.get("limiares"), dict):
                from .decodificacao_nlu import LimiaresNLU

                kwargs["limiares"] = LimiaresNLU(**config["limiares"])
            politica_cfg = config.get("politica_seletiva") or config.get("politica")
            if isinstance(politica_cfg, dict) or limiar_override is not None:
                from .decodificacao_nlu import PoliticaSeletivaNLU

                dados_politica = dict(politica_cfg) if isinstance(politica_cfg, dict) else {}
                if limiar_override is not None:
                    dados_politica["limiar_confianca"] = limiar_override
                kwargs["politica"] = PoliticaSeletivaNLU(**dados_politica)
            _servicos[chave] = ServicoNLU(**kwargs)
        return _servicos[chave]
