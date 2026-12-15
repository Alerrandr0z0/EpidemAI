"""Wrapper OpenVINO CPU zero-torch para modelos de embeddings."""
from __future__ import annotations

from epidemai.core.openvino_embedder import OpenVinoEmbedder

from .openvino_export import exportar_embedder_openvino, sha256_arquivo, sha256_arquivos

__all__ = ["OpenVinoEmbedder", "exportar_embedder_openvino", "sha256_arquivo", "sha256_arquivos"]
