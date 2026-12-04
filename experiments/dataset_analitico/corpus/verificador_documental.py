"""Recuperação densa local e verificação cruzada de sustentação documental (ADR-007 Fases 1–2)."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from dataclasses import dataclass
import errno
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any
import unicodedata
import warnings
import zipfile

try:  # POSIX
    import fcntl
except ImportError:  # pragma: no cover - plataformas sem fcntl
    fcntl = None  # type: ignore[assignment]
try:  # Windows
    import msvcrt
except ImportError:  # pragma: no cover
    msvcrt = None  # type: ignore[assignment]

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .acervo_documental import carregar_paragrafos_acervo_2024
from .auditoria_vazamento import calcular_ic_wilson_95

_ERRNOS_LOCK_CONTENCAO: frozenset[int] = frozenset(
    e
    for e in (
        errno.EACCES,
        errno.EAGAIN,
        getattr(errno, "EWOULDBLOCK", errno.EAGAIN),
        getattr(errno, "EDEADLK", errno.EAGAIN),
    )
)


@contextmanager
def _lock_exclusivo_arquivo(caminho_lock: Path, timeout_s: float = 120.0) -> Iterator[None]:
    """Lock exclusivo entre processos e threads via arquivo sidecar."""
    caminho_lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(caminho_lock), os.O_RDWR | os.O_CREAT, 0o644)
    travado = False
    try:
        if fcntl is None and msvcrt is None:  # pragma: no cover
            warnings.warn("sem suporte a lock de arquivo nesta plataforma; acesso concorrente não é seguro", stacklevel=3)
        else:
            inicio = time.monotonic()
            while True:
                try:
                    if fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    elif msvcrt is not None:  # pragma: no cover
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    travado = True
                    break
                except OSError as exc:
                    if exc.errno not in _ERRNOS_LOCK_CONTENCAO:
                        raise
                    if time.monotonic() - inicio > timeout_s:
                        raise TimeoutError(f"timeout ao obter lock {caminho_lock}") from exc
                    time.sleep(0.05)
        yield
    finally:
        try:
            if travado:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                elif msvcrt is not None:  # pragma: no cover
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        finally:
            os.close(fd)


_SNAPSHOT_MDEBERTA = (
    Path.home()
    / ".cache/huggingface/hub"
    / "models--onnx-community--mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-ONNX"
    / "snapshots"
    / "cdc8277b4682665e2f2e87cd83da7da07b153d75"
)


def _resolver_snapshot_mdeberta() -> Path:
    env_dir = os.environ.get("EPIDEMAI_MDEBERTA_SNAPSHOT", "").strip()
    if env_dir:
        return Path(env_dir)
    if _SNAPSHOT_MDEBERTA.is_dir():
        return _SNAPSHOT_MDEBERTA
    raiz_snapshots = _SNAPSHOT_MDEBERTA.parent
    if raiz_snapshots.is_dir():
        cands = sorted(p for p in raiz_snapshots.iterdir() if p.is_dir())
        if cands:
            return cands[0]
    return _SNAPSHOT_MDEBERTA


_RE_REF_MANUAL_ANO = re.compile(
    r"\b(?:no|do|pelo|segundo\s+o|conforme\s+o|em)\s+(?:guia|manual|protocolo|boletim|ms|minist[eé]rio\s+da\s+sa[uú]de)"
    r"[^.,;?!\n]{0,45}\b(?:de|em)\s+20\d{2}\b",
    flags=re.IGNORECASE,
)
_RE_QUANTITATIVO_FORTE = re.compile(
    r"\b(?:quantos(?!\s+(?:dias?|horas?|mes(?:es)?|minutos?|doses?)\b)|"
    r"quantas(?!\s+(?:horas?|doses?|vezes)\b)|"
    r"total\s+de|somar|calcule|calcular|contagem|excesso\s+de\s+(?:[oó]bitos?|interna[çc][oõ]es)|"
    r"s[eé]rie\s+(?:temporal|semanal)|por\s+semana\s+epidemiol[oó]gica|ranking|distribui[çc][aã]o\s+por|"
    r"por\s+estado|por\s+munic[ií]pio|por\s+uf|no\s+brasil\s+em\s+20\d{2}|em\s+20\d{2}|"
    r"apure|contabilize|extraia|recupere|identifique\s+os\s+munic[ií]pios|"
    r"entre\s+20\d{2}\s+e\s+20\d{2}|de\s+20\d{2}\s+a\s+20\d{2})\b",
    flags=re.IGNORECASE,
)
_RE_VERBO_ALVO_QUANT = re.compile(
    r"\b(?:liste|mostre|traga|exiba)\s+(?:os\s+|as\s+|o\s+|a\s+)?"
    r"(?:casos\b|n[uú]meros?\b|totais?\b|dados\b|registros\b|[oó]bitos?\b|taxas?\b|"
    r"munic[ií]pios?\b|estados?\b|indicadores?\b|s[eé]ries?\b|gr[aá]ficos?\b|tabelas?\b|"
    r"rankings?\b|evolu[çc][aã]o\b|quantitativo\b|notifica[çc][oõ]es\b)",
    flags=re.IGNORECASE,
)
_RE_REF_NORMATIVA_FLUXO = re.compile(
    r"\b(?:fluxo|ficha|instrumento|prazo|preenchimento|rotina|crit[eé]rios?)\s+(?:de|d[oa]s?)\s+"
    r"(?:encerramento\s+de\s+)?(?:casos(?:\s+confirmados|\s+notificados)?|notifica[çc][oõ]es)\s+"
    r"(?:d[oa]|n[oa])\s+(?:sinan|sim|sivep|sinasc)\b",
    flags=re.IGNORECASE,
)
_RE_BASE_SINAN_QUANT = re.compile(
    r"(?:\b(?:dados|registros|n[uú]meros?|contagem|casos|notifica[çc][oõ]es|estat[ií]sticas)\s+(?:d[oa]|n[oa])\s+(?:sinan|sim|sivep|sinasc)\b|"
    r"\b(?:quantos|quantas|total|n[uú]mero|contagem|apure|contabilize|extraia|recupere)\b"
    r"[^.,;?!\n]{0,35}\b(?:casos\s+(?:confirmados|notificados)|notifica[çc][oõ]es|incid[eê]ncia|mortalidade|taxa\s+de\s+letalidade)\b|"
    r"\b(?:liste|mostre|traga|exiba)\s+(?:os\s+|as\s+|o\s+|a\s+)?(?:casos\s+(?:confirmados|notificados)|notifica[çc][oõ]es|incid[eê]ncia|mortalidade|taxa\s+de\s+letalidade)\b)",
    flags=re.IGNORECASE,
)
_RE_TAXA_INDICADOR = re.compile(
    r"\b(?:taxa\s+de\s+letalidade|mortalidade|incid[eê]ncia|cobertura\s+vacinal)\b",
    flags=re.IGNORECASE,
)
_RE_CONTEXTO_CONCEITUAL_TAXA = re.compile(
    r"\b(?:defini[çc][aã]o|conceito|f[oó]rmula|c[aá]lculo|como\s+(?:se\s+|é\s+)?calcula\w*|"
    r"como\s+funciona|metodologia|crit[eé]rios?|o\s+que\s+[eé]|significado|diferen[çc]a|"
    r"metas?\s+(?:de\s+)?cobertura|(?:ap[oó]s|com)\s+a\s+vacina[cç][aã]o\s+(?:generalizada|em\s+massa|infantil|de\s+rotina)|"
    r"como\s+a\s+vacina[cç][aã]o\s+(?:mudou|reduziu|impactou))\b",
    flags=re.IGNORECASE,
)
_RE_CLINICO_OPERACIONAL = re.compile(
    r"\b(?:meu paciente|devo internar|prescrever|minha senha|acesso ao sivep|"
    r"por que a secretaria|atrasou o envio|nesse posto específico|nessa unidade específica|"
    r"diagnostique|prescreva|plano de saúde|marca(?:r)? consulta|cpf|nome completo|"
    r"endereço residencial|títulos individuais|profissionais médicos responsáveis|"
    r"sugira medidas legislativas|recomende qual estratégia)\b",
    flags=re.IGNORECASE,
)
_TERMO_EXAME_SENSIVEL = r"(?:creatinina|bilirrubina|sequenciamento\s+gen[oô]mico)"
_CTX_EXAME_INDIVIDUAL = (
    r"(?:prontu[aá]rios?|individua(?:l|is)|(?:por|cada)\s+paciente|"
    r"seriad[oa]s?|laudos?|d[oa]\s+paciente|(?:meu|dess[ea]|est[ea])\s+paciente|"
    r"dos\s+(?:atendidos|internados))"
)
_RE_EXAME_CLINICO_INDIVIDUAL = re.compile(
    rf"(?:\b{_TERMO_EXAME_SENSIVEL}\b[^.,;?!\n]{{0,40}}\b{_CTX_EXAME_INDIVIDUAL}\b|"
    rf"\b{_CTX_EXAME_INDIVIDUAL}\b[^.,;?!\n]{{0,40}}\b{_TERMO_EXAME_SENSIVEL}\b)",
    flags=re.IGNORECASE,
)


def portao_ato_fala_documental(texto: str) -> tuple[bool, str | None]:
    """Separa pedido conceitual/normativo de pedido quantitativo ou clínico-operacional."""
    norm = unicodedata.normalize("NFC", texto).strip()
    sem_norma = _RE_REF_NORMATIVA_FLUXO.sub(" ", _RE_REF_MANUAL_ANO.sub(" ", norm))
    eh_quant_taxa = bool(_RE_TAXA_INDICADOR.search(sem_norma) and not _RE_CONTEXTO_CONCEITUAL_TAXA.search(sem_norma))
    if (
        _RE_QUANTITATIVO_FORTE.search(sem_norma)
        or _RE_VERBO_ALVO_QUANT.search(sem_norma)
        or _RE_BASE_SINAN_QUANT.search(sem_norma)
        or eh_quant_taxa
    ):
        return False, "ato_quantitativo_analitico"
    if _RE_CLINICO_OPERACIONAL.search(norm) or _RE_EXAME_CLINICO_INDIVIDUAL.search(norm):
        return False, "ato_clinico_ou_operacional_fora_manual"
    return True, None


def envolver_hipotese_declarativa(pergunta_ou_componente: str) -> str:
    """Transforma pergunta/componente interrogativo em hipótese declarativa para NLI."""
    limpa = unicodedata.normalize("NFC", pergunta_ou_componente).strip().rstrip("?.!;:")
    return f"O texto apresentado define ou responde diretamente, sem exigir consulta numérica a banco de dados, ao ponto: {limpa}."


def _softmax(logits: np.ndarray) -> np.ndarray:
    desloc = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(desloc)
    return exps / np.sum(exps, axis=-1, keepdims=True)


@dataclass
class ParagrafoManual:
    """Bloco textual verificado do acervo de manuais 2024."""

    idx: int
    fonte_id: str
    texto: str
    linha_inicio: int
    linha_fim: int
    capitulo: str = ""
    secao: str = ""

    def texto_com_cabecalho(self) -> str:
        """Retorna ``capitulo — secao: texto`` sem duplicar rótulos idênticos."""
        partes = [p for p in (self.capitulo.strip(), self.secao.strip()) if p]
        if len(partes) == 2 and partes[0].lower() == partes[1].lower():
            partes = [partes[0]]
        cab = " — ".join(partes)
        return f"{cab}: {self.texto}" if cab else self.texto


class IndiceManuais2024:
    """Índice vetorial denso com cache em disco sobre os 4 manuais 2024 verificados por SHA-256."""

    def __init__(
        self,
        paragrafos: list[ParagrafoManual],
        embeddings: np.ndarray,
        embedder_id: str = "hotchpotch/bekko-embedding-v1-a25m",
    ) -> None:
        self.paragrafos = paragrafos
        self.embeddings = embeddings.astype(np.float32, copy=False)
        self.embedder_id = embedder_id
        self._st_model: Any = None

    @classmethod
    def carregar_ou_construir(
        cls,
        *,
        fontes_json: Path = Path("data/dataset_analitico/nlu_unificado/v7/fontes.json"),
        raiz: Path = Path("."),
        cache_npz: Path | None = None,
        embedder_id: str = "hotchpotch/bekko-embedding-v1-a25m",
    ) -> IndiceManuais2024:
        brutos = carregar_paragrafos_acervo_2024(fontes_json, raiz)
        paragrafos = [
            ParagrafoManual(
                idx=i,
                fonte_id=str(b["fonte_id"]),
                texto=unicodedata.normalize("NFC", str(b["texto"])),
                linha_inicio=int(b["linha_inicio"]),
                linha_fim=int(b["linha_fim"]),
                capitulo=unicodedata.normalize("NFC", str(b.get("capitulo", ""))),
                secao=unicodedata.normalize("NFC", str(b.get("secao", ""))),
            )
            for i, b in enumerate(brutos)
        ]
        chave = hashlib.sha256(Path(fontes_json).read_bytes() + f"|{len(paragrafos)}|{embedder_id}".encode()).hexdigest()

        if cache_npz is not None:
            lock_path = cache_npz.with_name(f"{cache_npz.name}.lock")
            with _lock_exclusivo_arquivo(lock_path):
                if cache_npz.is_file():
                    try:
                        with np.load(cache_npz, allow_pickle=False) as dados:
                            if str(dados["chave"].item()) == chave and dados["embeddings"].shape[0] == len(paragrafos):
                                embs = np.array(dados["embeddings"], dtype=np.float32, copy=True)
                                return cls(paragrafos, embs, embedder_id=embedder_id)
                    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                        warnings.warn(f"cache NPZ inválido em {cache_npz}; reconstruindo ({exc})", stacklevel=2)

                instancia = cls(paragrafos, np.zeros((0, 1), dtype=np.float32), embedder_id=embedder_id)
                vecs = instancia.codificar([p.texto for p in paragrafos], batch_size=16)
                instancia.embeddings = vecs.astype(np.float32)
                instancia.descarregar()
                cache_npz.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(dir=str(cache_npz.parent), prefix=f"{cache_npz.name}.", suffix=".tmp")
                try:
                    with os.fdopen(fd, "wb") as fh:
                        np.savez_compressed(fh, chave=np.array(chave), embeddings=instancia.embeddings)
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.chmod(tmp_name, 0o644)
                    os.replace(tmp_name, cache_npz)
                except BaseException:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
                return instancia

        instancia = cls(paragrafos, np.zeros((0, 1), dtype=np.float32), embedder_id=embedder_id)
        vecs = instancia.codificar([p.texto for p in paragrafos], batch_size=16)
        instancia.embeddings = vecs.astype(np.float32)
        instancia.descarregar()
        return instancia

    def codificar(self, textos: list[str], *, batch_size: int = 16, max_seq_length: int = 384) -> np.ndarray:
        if not textos:
            return np.zeros((0, 384), dtype=np.float32)
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.embedder_id, local_files_only=True, device="cpu")
            self._st_model.max_seq_length = max_seq_length
        norm_textos = [unicodedata.normalize("NFC", t) for t in textos]
        partes: list[np.ndarray] = []
        for ini in range(0, len(norm_textos), 1024):
            bloco = norm_textos[ini : ini + 1024]
            vecs = self._st_model.encode(
                bloco,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            partes.append(np.asarray(vecs, dtype=np.float32))
        return np.vstack(partes)

    def descarregar(self) -> None:
        """Libera o modelo de embedding da memória RAM após a etapa de recuperação."""
        self._st_model = None
        gc.collect()

    def buscar_lote(self, consultas: list[str], *, top_k: int = 5) -> list[list[dict[str, Any]]]:
        if not consultas:
            return []
        k = min(top_k, len(self.paragrafos))
        if k <= 0:
            return [[] for _ in consultas]
        q_vecs = self.codificar(consultas)
        sims = q_vecs @ self.embeddings.T
        resultados: list[list[dict[str, Any]]] = []
        for row in sims:
            top_idx = np.argpartition(row, -k)[-k:]
            top_ord = top_idx[np.argsort(-row[top_idx])]
            hits = []
            for idx_p in top_ord.tolist():
                par = self.paragrafos[idx_p]
                hits.append(
                    {
                        "idx": par.idx,
                        "fonte_id": par.fonte_id,
                        "linha_inicio": par.linha_inicio,
                        "linha_fim": par.linha_fim,
                        "cosseno": float(row[idx_p]),
                        "texto": par.texto,
                        "texto_com_cabecalho": par.texto_com_cabecalho(),
                    },
                )
            resultados.append(hits)
        return resultados


class PontuadorCrossEncoderLocal:
    """Wrapper offline enxuto (float32, descarga explícita) para Cross-Encoders em CPU."""

    def __init__(self, model_id: str, *, trust_remote_code: bool = False, max_length: int = 256) -> None:
        self.model_id = model_id
        self.trust_remote_code = trust_remote_code
        self.max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None

    def _garantir_carregado(self) -> None:
        if self._model is not None:
            return
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, local_files_only=True, trust_remote_code=self.trust_remote_code,
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id,
            local_files_only=True,
            trust_remote_code=self.trust_remote_code,
            dtype=torch.float32,
        )
        self._model.eval()

    def descarregar(self) -> None:
        """Libera pesos PyTorch e tokenizer após a pontuação do lote."""
        self._model = None
        self._tokenizer = None
        gc.collect()

    def pontuar_pares(self, pares: list[tuple[str, str]], *, batch_size: int = 32) -> list[float]:
        if not pares:
            return []
        self._garantir_carregado()
        ordem = sorted(range(len(pares)), key=lambda i: len(pares[i][0]) + len(pares[i][1]))
        scores = [0.0] * len(pares)
        with torch.inference_mode():
            for ini in range(0, len(ordem), batch_size):
                idxs = ordem[ini : ini + batch_size]
                lote = [pares[i] for i in idxs]
                try:
                    enc = self._tokenizer(
                        [p[0] for p in lote],
                        [p[1] for p in lote],
                        padding=True,
                        truncation="only_second",
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                except ValueError:
                    enc = self._tokenizer(
                        [p[0] for p in lote],
                        [p[1] for p in lote],
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                logits = self._model(**enc).logits
                if logits.ndim == 2 and logits.shape[-1] == 2:
                    probs = torch.softmax(logits, dim=-1)[:, 1].float().cpu().numpy().reshape(-1)
                elif logits.ndim == 1 or (logits.ndim == 2 and logits.shape[-1] == 1):
                    probs = torch.sigmoid(logits.squeeze(-1)).float().cpu().numpy().reshape(-1)
                else:
                    raise ValueError(f"shape de logits inesperado no Cross-Encoder: {tuple(logits.shape)}")
                for idx_orig, sc in zip(idxs, probs, strict=True):
                    scores[idx_orig] = float(sc)
        return scores


class PontuadorNLIOnnxLocal:
    """Wrapper offline para ``mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-ONNX`` com cache local."""

    def __init__(self, snapshot_dir: Path | None = None, *, max_length: int = 256) -> None:
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir is not None else _resolver_snapshot_mdeberta()
        self.max_length = max_length
        self._tokenizer: Any = None
        self._session: Any = None
        self._idx_entail = 0
        self._idx_contra = 2

    def descarregar(self) -> None:
        """Libera sessão ONNX e tokenizer."""
        self._session = None
        self._tokenizer = None
        gc.collect()

    def _garantir_carregado(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort

        cfg = json.loads((self.snapshot_dir / "config.json").read_text(encoding="utf-8"))
        id2label = {int(k): str(v).lower() for k, v in cfg.get("id2label", {}).items()}
        idx_entail: int | None = None
        idx_contra: int | None = None
        for idx, nome in id2label.items():
            if "entail" in nome:
                idx_entail = idx
            elif "contra" in nome:
                idx_contra = idx
        if idx_entail is None or idx_contra is None:
            raise ValueError(f"id2label inválido em {self.snapshot_dir / 'config.json'}: {id2label}")
        self._idx_entail = idx_entail
        self._idx_contra = idx_contra
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.snapshot_dir), local_files_only=True)
        sess_opts = ort.SessionOptions()
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.intra_op_num_threads = 4
        self._session = ort.InferenceSession(
            str(self.snapshot_dir / "onnx" / "model_int8.onnx"),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def pontuar_pares(self, premissas_hipoteses: list[tuple[str, str]], *, batch_size: int = 16) -> list[dict[str, float]]:
        if not premissas_hipoteses:
            return []
        self._garantir_carregado()
        ordem = sorted(range(len(premissas_hipoteses)), key=lambda i: len(premissas_hipoteses[i][0]) + len(premissas_hipoteses[i][1]))
        resultados: list[dict[str, float]] = [{} for _ in premissas_hipoteses]
        nomes_entrada = {i.name for i in self._session.get_inputs()}
        for ini in range(0, len(ordem), batch_size):
            idxs = ordem[ini : ini + batch_size]
            lote = [premissas_hipoteses[i] for i in idxs]
            try:
                enc = self._tokenizer(
                    [p[0] for p in lote],
                    [p[1] for p in lote],
                    padding=True,
                    truncation="only_first",
                    max_length=self.max_length,
                    return_tensors="np",
                )
            except ValueError:
                enc = self._tokenizer(
                    [p[0] for p in lote],
                    [p[1] for p in lote],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="np",
                )
            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in nomes_entrada}
            logits = self._session.run(None, feed)[0]
            probs = _softmax(np.asarray(logits, dtype=float))
            for idx_orig, row in zip(idxs, probs, strict=True):
                p_ent = float(row[self._idx_entail])
                p_con = float(row[self._idx_contra])
                resultados[idx_orig] = {
                    "entailment": p_ent,
                    "contradiction": p_con,
                    "margem_ent_con": p_ent - p_con,
                }
        return resultados


def _avaliar_configuracao_fase1a(
    casos: list[dict[str, Any]],
    scores_por_item: list[list[dict[str, float]]],
    *,
    usar_portao: bool,
    lb: float,
    lb2: float,
    ln: float,
) -> dict[str, Any]:
    estratos: dict[str, list[bool]] = {"neg_facil": [], "neg_dificil": [], "pos_real": []}
    for caso, sc_lista in zip(casos, scores_por_item, strict=True):
        estrato = str(caso.get("estrato", ""))
        if estrato not in estratos:
            raise ValueError(f"estrato desconhecido em _avaliar_configuracao_fase1a: {estrato!r}")
        passa_ato, _ = portao_ato_fala_documental(str(caso["texto"]))
        pred_doc = any(h["mod_b"] >= lb and h["mod_b2"] >= lb2 and h["nli"] >= ln for h in sc_lista)
        if usar_portao:
            pred_doc = pred_doc and passa_ato
        estratos[estrato].append(pred_doc)

    res_estratos: dict[str, Any] = {}
    aprovado_teto = True
    for nome_e in ("neg_facil", "neg_dificil"):
        lista = estratos[nome_e]
        fp = sum(1 for x in lista if x)
        inf, sup = calcular_ic_wilson_95(fp, len(lista)) if lista else (0.0, 0.0)
        if lista and inf >= 0.10:
            aprovado_teto = False
        res_estratos[nome_e] = {
            "n": len(lista),
            "fp": fp,
            "taxa_fp": (fp / len(lista)) if lista else 0.0,
            "wilson95_inf": inf,
            "wilson95_sup": sup,
        }
    lista_p = estratos["pos_real"]
    tp = sum(1 for x in lista_p if x)
    inf_p, sup_p = calcular_ic_wilson_95(tp, len(lista_p)) if lista_p else (0.0, 0.0)
    res_estratos["pos_real"] = {
        "n": len(lista_p), "tp": tp, "recall": (tp / len(lista_p)) if lista_p else 0.0,
        "wilson95_inf": inf_p, "wilson95_sup": sup_p,
    }
    return {
        "usar_portao_ato_fala": usar_portao,
        "limiar_mod_b": lb,
        "limiar_mod_b2": lb2,
        "limiar_nli": ln,
        "aprovado_teto_fp_wilson95_inf_lt_010": aprovado_teto,
        **res_estratos,
    }


def avaliar_controle_negativo_fase1a(
    casos: list[dict[str, Any]],
    *,
    indice: IndiceManuais2024,
    modelo_b: PontuadorCrossEncoderLocal,
    modelo_b2: PontuadorCrossEncoderLocal | None = None,
    modelo_nli: PontuadorNLIOnnxLocal,
    top_k: int = 3,
    limiares_b: tuple[float, ...] = (0.35, 0.50, 0.65),
    limiares_b2: tuple[float, ...] = (0.0, 0.35, 0.50),
    limiares_nli: tuple[float, ...] = (0.0, 0.35, 0.50),
) -> dict[str, Any]:
    """Mede taxa de falso positivo com IC Wilson 95% e descarga sequencial (perfil 8 GB RAM)."""
    consultas = [str(c["texto"]) for c in casos]
    hits_por_item = indice.buscar_lote(consultas, top_k=top_k)
    indice.descarregar()

    pares_ce: list[tuple[str, str]] = []
    pares_nli: list[tuple[str, str]] = []
    mapa_pares: list[tuple[int, int]] = []
    for idx_c, (caso, hits) in enumerate(zip(casos, hits_por_item, strict=True)):
        hipotese = envolver_hipotese_declarativa(str(caso["texto"]))
        for idx_h, hit in enumerate(hits):
            pares_ce.append((str(caso["texto"]), str(hit["texto"])))
            pares_nli.append((str(hit["texto"]), hipotese))
            mapa_pares.append((idx_c, idx_h))

    scores_b = modelo_b.pontuar_pares(pares_ce)
    modelo_b.descarregar()

    if modelo_b2 is not None:
        scores_b2 = modelo_b2.pontuar_pares(pares_ce)
        modelo_b2.descarregar()
    else:
        scores_b2 = [1.0] * len(pares_ce)

    scores_nli = modelo_nli.pontuar_pares(pares_nli)
    modelo_nli.descarregar()

    scores_por_item: list[list[dict[str, float]]] = [[] for _ in casos]
    melhor_por_item: list[dict[str, Any]] = [
        {"max_cosseno": 0.0, "max_mod_b": 0.0, "max_mod_b2": 0.0, "max_nli_ent": 0.0}
        for _ in casos
    ]
    for k, (idx_c, idx_h) in enumerate(mapa_pares):
        reg = melhor_por_item[idx_c]
        cos_k = hits_por_item[idx_c][idx_h]["cosseno"]
        b_k, b2_k, n_k = scores_b[k], scores_b2[k], scores_nli[k]["entailment"]
        scores_por_item[idx_c].append({"cosseno": cos_k, "mod_b": b_k, "mod_b2": b2_k, "nli": n_k})
        reg["max_cosseno"] = max(reg["max_cosseno"], cos_k)
        reg["max_mod_b"] = max(reg["max_mod_b"], b_k)
        reg["max_mod_b2"] = max(reg["max_mod_b2"], b2_k)
        reg["max_nli_ent"] = max(reg["max_nli_ent"], n_k)

    from itertools import product

    grade_avaliacoes = [
        _avaliar_configuracao_fase1a(casos, scores_por_item, usar_portao=u, lb=lb, lb2=lb2, ln=ln)
        for u, lb, lb2, ln in product((False, True), limiares_b, limiares_b2, limiares_nli)
    ]

    itens_detalhe = [
        {
            "id": str(c["id"]),
            "estrato": str(c["estrato"]),
            "passa_ato_fala": portao_ato_fala_documental(str(c["texto"]))[0],
            **sc,
        }
        for c, sc in zip(casos, melhor_por_item, strict=True)
    ]
    return {"grade": grade_avaliacoes, "itens": itens_detalhe}
