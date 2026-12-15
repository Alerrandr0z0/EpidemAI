"""Planejador de consultas encoder-only (Schema-Guided + GLiNER2 + Scope Gate)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import hashlib
import logging
from pathlib import Path
import re
import threading
from types import SimpleNamespace
from typing import Any, Protocol, cast

from .catalogo import Catalogo, Operacao, Planejamento
from .contratos import ExtratorSpans, SpanExtraido
from .escopo import (
    _RE_ESCOPO_ACUMULADO,
    SHADOW_LABELS_PADRAO,
    _norm,
    avaliar_escopo_e_planejar,
    detectar_intencao_estrutural,
    operacao_compativel_com_intencao,
    rotulos_para_operacao,
)


class PareadorOperacao(Protocol):
    """Seleciona a operação candidata do catálogo para uma pergunta."""

    def selecionar(self, pergunta: str, catalogo: Catalogo) -> Operacao | None: ...


def _texto_operacao(op: Operacao) -> str:
    if op.metricas_suportadas:
        return f"{op.rotulo}. Métricas: {', '.join(op.metricas_suportadas)}. {op.descricao}"
    recorte_pos = re.split(
        r"\bsem\s+(?:recortes?|estratifica[çc][ãa]o|detalhe)\b",
        op.recorte_publico,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    params = ", ".join(op.parametros.keys())
    return f"{op.rotulo}. {op.descricao} {recorte_pos} Parâmetros: {params}."


def _codificar_com_prompt(modelo: Any, textos: list[str], *, prompt_name: str) -> Any:
    """Usa prompt assimétrico quando o embedder suporta (ex.: Colibri), com fallback seguro."""
    try:
        return modelo.encode(textos, normalize_embeddings=True, prompt_name=prompt_name)
    except TypeError:
        return modelo.encode(textos, normalize_embeddings=True)


class _PareadorBekkoLazy:
    def __init__(
        self,
        modelo_nome: str = "colibri-32k-ov-int8",
        obter_modelo_embedding: Callable[[], Any] | None = None,
        *,
        embedding_openvino_dir: Path | None = None,
        torch_threads: int = 4,
    ) -> None:
        self._modelo_nome = modelo_nome
        self._obter_modelo_embedding = obter_modelo_embedding
        self._embedding_openvino_dir = embedding_openvino_dir
        self._torch_threads = int(torch_threads)
        self._modelo: Any = None
        self._cache: dict[str, tuple[list[Operacao], Any]] = {}

    def _resolver_modelo(self) -> Any:
        if self._modelo is not None:
            return self._modelo
        if self._obter_modelo_embedding is not None:
            try:
                self._modelo = self._obter_modelo_embedding()
            except Exception:  # noqa: BLE001
                log.warning("Embedder compartilhado indisponível; usando fallback local.", exc_info=True)
        if self._modelo is None:
            from epidemai.core.config import settings
            from epidemai.core.openvino_embedder import OpenVinoEmbedder

            ov_dir = self._embedding_openvino_dir
            if ov_dir is None:
                cand = Path(self._modelo_nome)
                if cand.is_dir() and (cand / "tokenizer.json").is_file():
                    ov_dir = cand
                elif self._modelo_nome == "colibri-32k-ov-int8":
                    ov_dir = settings.embedding_openvino_dir
            if ov_dir is not None and Path(ov_dir).is_dir() and (Path(ov_dir) / "tokenizer.json").is_file():
                try:
                    emb = OpenVinoEmbedder(ov_dir, threads=self._torch_threads)
                    emb._localizar_xml()
                    self._modelo = emb
                except Exception:  # noqa: BLE001
                    log.warning("OpenVinoEmbedder indisponível em %s; usando SentenceTransformer.", ov_dir, exc_info=True)
        if self._modelo is None:
            from sentence_transformers import SentenceTransformer

            nome_hf = (
                self._modelo_nome
                if "/" in self._modelo_nome or Path(self._modelo_nome).is_dir()
                else "hotchpotch/bekko-embedding-v1-a25m"
            )
            self._modelo = SentenceTransformer(nome_hf, local_files_only=True)
        return self._modelo

    def selecionar(self, pergunta: str, catalogo: Catalogo) -> Operacao | None:
        if not catalogo.operacoes:
            return None
        if len(catalogo.operacoes) == 1:
            return catalogo.operacoes[0]
        import numpy as np

        modelo = self._resolver_modelo()
        textos = [_texto_operacao(o) for o in catalogo.operacoes]
        chave = hashlib.sha256(
            "|".join(f"{o.id}:{txt}" for o, txt in zip(catalogo.operacoes, textos, strict=True)).encode("utf-8")
        ).hexdigest()
        if chave not in self._cache:
            embs = np.asarray(
                _codificar_com_prompt(modelo, textos, prompt_name="document"),
                dtype=np.float32,
            )
            self._cache[chave] = (list(catalogo.operacoes), embs)
        ops, op_embs = self._cache[chave]
        q_emb = np.asarray(
            _codificar_com_prompt(modelo, [pergunta], prompt_name="query"),
            dtype=np.float32,
        )
        scores = (op_embs @ q_emb[0]).tolist()
        tem_ano = bool(re.search(r"\b(?:19\d{2}|20[0-3]\d)\b", pergunta))
        p_norm = pergunta.lower()
        tem_acumulado = bool(_RE_ESCOPO_ACUMULADO.search(p_norm))
        p_ascii = _norm(pergunta)
        intencao = detectar_intencao_estrutural(pergunta)
        ajustados = []
        for sc, op in zip(scores, ops, strict=True):
            bonus = 0.0
            if intencao is not None:
                if operacao_compativel_com_intencao(op, intencao, pergunta):
                    bonus += 0.50
                else:
                    bonus -= 0.50
            elif op.tipo_resultado in ("inteiro", "numero"):
                bonus += 0.12
            if tem_ano and "ano" in op.parametros:
                bonus += 0.15
            elif tem_acumulado and "ano" not in op.parametros:
                bonus += 0.15
            elif not tem_ano and not tem_acumulado and "ano" in op.parametros:
                bonus += 0.08
            matched_len = max(
                (
                    len(mn)
                    for mn in (_norm(m) for m in op.metricas_suportadas)
                    if mn and re.search(rf"(?<![a-z0-9]){re.escape(mn)}(?![a-z0-9])", p_ascii)
                ),
                default=0,
            )
            if matched_len:
                bonus += 0.10 + 0.015 * min(30, matched_len)
            ajustados.append(sc + bonus)
        best_idx = max(range(len(ajustados)), key=ajustados.__getitem__)
        return ops[best_idx]


log = logging.getLogger(__name__)


def _compilar_ov_encoder(openvino_xml: Path, enc_cfg: Any, *, num_threads: int) -> Any:
    """Compila o encoder OpenVINO CPU e devolve wrapper compatível com ``torch.nn.Module``."""
    import numpy as np
    import torch

    from ..core.openvino_runtime import liberar_memoria_arena, obter_core_openvino

    core = obter_core_openvino()
    compiled = core.compile_model(
        str(openvino_xml),
        "CPU",
        {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": int(num_threads)},
    )
    liberar_memoria_arena()

    class _OvEncoder(torch.nn.Module):
        def __init__(self, comp: Any, cfg: Any) -> None:
            super().__init__()
            self._comp = comp
            self.config = cfg

        def forward(self, input_ids: Any = None, attention_mask: Any = None, **kwargs: Any) -> Any:
            _ = kwargs
            ids_np = input_ids.detach().cpu().numpy().astype(np.int64, copy=False)
            mask_np = attention_mask.detach().cpu().numpy().astype(np.int64, copy=False)
            out = self._comp([ids_np, mask_np])[0]
            return SimpleNamespace(
                last_hidden_state=torch.from_numpy(np.asarray(out, dtype=np.float32))
            )

    return _OvEncoder(compiled, enc_cfg)


def _carregar_gliner2_openvino_leve(
    openvino_xml: Path | None,
    *,
    num_threads: int = 4,
) -> Any | None:
    """Carrega ``GLiNER2`` sem instanciar o encoder PyTorch (heads-only + OpenVINO)."""
    if openvino_xml is None:
        return None
    xml_path = Path(openvino_xml)
    ov_dir = xml_path.parent
    heads_path = ov_dir / "gliner2_heads.safetensors"
    cfg_path = ov_dir / "config.json"
    enc_cfg_dir = ov_dir / "encoder_config"
    tok_path = ov_dir / "tokenizer.json"
    if not (
        xml_path.is_file()
        and heads_path.is_file()
        and cfg_path.is_file()
        and enc_cfg_dir.is_dir()
        and tok_path.is_file()
    ):
        return None
    try:
        import json
        from safetensors import safe_open
        import torch
        from transformers import AutoConfig, PreTrainedTokenizerFast
        from gliner2.inference.engine import GLiNER2
        from gliner2.model import ExtractorConfig

        cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
        enc_cfg = AutoConfig.from_pretrained(str(enc_cfg_dir), local_files_only=True)
        ext_cfg = ExtractorConfig.from_dict(cfg_json)
        tok_trim = PreTrainedTokenizerFast(
            tokenizer_file=str(tok_path),
            unk_token="[UNK]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            sep_token="[SEP]",
            mask_token="[MASK]",
        )
        heads_sd: dict[str, Any] = {}
        with safe_open(str(heads_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith("encoder."):
                    heads_sd[k] = f.get_tensor(k)

        with torch.device("meta"):
            modelo = GLiNER2(ext_cfg, encoder_config=enc_cfg, tokenizer=tok_trim)
        modelo.encoder = None
        modelo.to_empty(device="cpu")
        missing, _ = modelo.load_state_dict(heads_sd, strict=False)
        faltantes_heads = [k for k in missing if not k.startswith("encoder.")]
        if faltantes_heads:
            raise RuntimeError(f"pesos de cabeça ausentes: {faltantes_heads[:5]}")

        modelo.encoder = _compilar_ov_encoder(xml_path, enc_cfg, num_threads=num_threads)
        modelo.eval()
        return modelo
    except Exception:  # noqa: BLE001
        log.warning(
            "Carga leve GLiNER2 OpenVINO indisponível (%s); usando fallback completo.",
            openvino_xml,
            exc_info=True,
        )
        return None


def _tentar_ativar_openvino_gliner2(
    modelo: Any,
    openvino_xml: Path | None,
    *,
    num_threads: int = 4,
) -> bool:
    """Substitui ``modelo.encoder`` por OpenVINO CPU compilado; fallback seguro para PyTorch."""
    if openvino_xml is None or not Path(openvino_xml).exists():
        return False
    try:
        from ..core.openvino_runtime import liberar_memoria_arena

        cfg_enc = modelo.encoder.config
        modelo.encoder = None
        liberar_memoria_arena()
        modelo.encoder = _compilar_ov_encoder(
            Path(openvino_xml), cfg_enc, num_threads=num_threads
        )
        return True
    except Exception:  # noqa: BLE001
        log.warning("GLiNER2 OpenVINO indisponível (%s); usando PyTorch.", openvino_xml, exc_info=True)
        return False


class _ExtratorGLiNER2Lazy:
    def __init__(
        self,
        modelo_id: str = "fastino/gliner2-multi-v1",
        *,
        openvino_xml: Path | None = None,
        torch_threads: int = 4,
    ) -> None:
        self._modelo_id = modelo_id
        self._openvino_xml = openvino_xml
        self._torch_threads = int(torch_threads)
        self._modelo: Any = None
        self._modelo_numpy: Any = None
        self.usando_openvino: bool = False

    def extrair(self, pergunta: str, rotulos: list[str]) -> list[SpanExtraido]:
        if self._modelo_numpy is None and self._modelo is None:
            from .gliner2_numpy import ExtratorGLiNER2NumPy

            extrator_np = ExtratorGLiNER2NumPy.carregar(
                self._openvino_xml, num_threads=self._torch_threads
            )
            if extrator_np is not None:
                self._modelo_numpy = extrator_np
                self.usando_openvino = True

        if self._modelo_numpy is not None:
            return cast(
                list[SpanExtraido],
                self._modelo_numpy.extrair(pergunta, rotulos, threshold=0.30),
            )

        from gliner2 import GLiNER2
        import torch

        if self._modelo is None:
            if self._torch_threads > 0:
                torch.set_num_threads(self._torch_threads)
            modelo_leve = _carregar_gliner2_openvino_leve(
                self._openvino_xml, num_threads=self._torch_threads
            )
            if modelo_leve is not None:
                self._modelo = modelo_leve
                self.usando_openvino = True
            else:
                self._modelo = GLiNER2.from_pretrained(self._modelo_id, local_files_only=True)
                self.usando_openvino = _tentar_ativar_openvino_gliner2(
                    self._modelo, self._openvino_xml, num_threads=self._torch_threads
                )
        res = self._modelo.extract_entities(
            pergunta, rotulos, threshold=0.30, include_confidence=True, include_spans=True
        )
        out: list[SpanExtraido] = []
        ents_dict = res.get("entities", {}) if isinstance(res, dict) else {}
        for rot, itens in ents_dict.items():
            for it in itens:
                if isinstance(it, dict):
                    txt = str(it.get("text", ""))
                    ini = int(it.get("start", max(0, pergunta.find(txt))))
                    fim = int(it.get("end", ini + len(txt)))
                    sc = float(it.get("confidence") or it.get("score") or 0.5)
                else:
                    txt = str(it)
                    ini = max(0, pergunta.find(txt))
                    fim = ini + len(txt)
                    sc = 0.5
                if txt:
                    out.append(SpanExtraido(texto=txt, rotulo=str(rot), inicio=ini, fim=fim, score=sc))
        return out


class PlanejadorEncoder:
    """Planejador zero-shot encoder-only para catálogos declarativos (sem LLM)."""

    def __init__(
        self,
        catalogo: Catalogo,
        *,
        pareador: PareadorOperacao | None = None,
        extrator: ExtratorSpans | None = None,
        modelo_extrator: str = "fastino/gliner2-multi-v1",
        modelo_embedding: str = "colibri-32k-ov-int8",
        score_shadow_min: float = 0.35,
        obter_modelo_embedding: Callable[[], Any] | None = None,
        openvino_xml: Path | None = None,
        embedding_openvino_dir: Path | None = None,
        torch_threads: int = 4,
    ) -> None:
        self.catalogo = catalogo
        self._pareador: PareadorOperacao = pareador or _PareadorBekkoLazy(
            modelo_embedding,
            obter_modelo_embedding=obter_modelo_embedding,
            embedding_openvino_dir=embedding_openvino_dir,
            torch_threads=torch_threads,
        )
        self._extrator: ExtratorSpans = extrator or _ExtratorGLiNER2Lazy(
            modelo_extrator, openvino_xml=openvino_xml, torch_threads=torch_threads
        )
        self._score_shadow_min = score_shadow_min
        self._lock = threading.Lock()

    def planejar(
        self,
        pergunta: str,
        historico: Iterable[dict[str, Any]],
    ) -> Planejamento:
        """Seleciona operação, extrai parâmetros literais e valida escopo deterministicamente."""
        _ = historico  # contrato não herda argumentos implícitos de histórico
        if not self.catalogo.operacoes:
            return avaliar_escopo_e_planejar(
                pergunta, self.catalogo, None, [], [], {}, score_shadow_min=self._score_shadow_min
            )
        with self._lock:
            op = self._pareador.selecionar(pergunta, self.catalogo)
            if op is None:
                return avaliar_escopo_e_planejar(
                    pergunta, self.catalogo, None, [], [], {}, score_shadow_min=self._score_shadow_min
                )
            rotulos_slots, mapa = rotulos_para_operacao(op)
            shadow_mapa = dict(SHADOW_LABELS_PADRAO)
            if op.shadow_labels:
                shadow_mapa.update(op.shadow_labels)
            shadow_vals = list(shadow_mapa.values())
            spans = self._extrator.extrair(pergunta, rotulos_slots + shadow_vals)
        spans_slots = [s for s in spans if s.rotulo in mapa]
        spans_shadow = [s for s in spans if s.rotulo not in mapa]
        return avaliar_escopo_e_planejar(
            pergunta,
            self.catalogo,
            op,
            spans_slots,
            spans_shadow,
            mapa,
            score_shadow_min=self._score_shadow_min,
        )
