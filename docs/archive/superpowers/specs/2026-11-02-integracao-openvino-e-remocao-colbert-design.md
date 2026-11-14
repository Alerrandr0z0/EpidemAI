# Design: Integração de Produção do OpenVINO INT8 e Limpeza do ColBERT

**Data:** 2026-11-02  
**Tamanho:** Pequeno/Médio (adição de `OpenVinoReranker`, remoção do módulo experimental `colbert.py`, atualização de `Settings` e `Retriever`).

---

## 1. Intenção e Justificativa

Na investigação de backends e quantização, comprovamos empiricamente que o **OpenVINO INT8 (com calibração PT-BR via NNCF)** é o melhor motor de rerank para o processador Intel Core i5-12450H:
- Reduz a latência total do pipeline em mais de **55%** (~630 ms vs ~1.380 ms).
- Preserva **100% dos acertos da baseline** (zero perdas em Success@3, Success@5 e Contexto Ouro nos 19 casos ativos).

Por outro lado, o **ColBERT** (`FastEmbed` / `answerai-colbert-small-v1`) mostrou-se inviável neste projeto:
- É voltado para o idioma inglês e perdeu acurácia em português (Success@3 caiu de 89,5% para 78,9%).
- Teve latência 3x maior (~3.530 ms) por codificar passagens dinamicamente a cada consulta.
- O usuário determinou a limpeza completa de ColBERT da codebase para manter a arquitetura limpa e sem código morto.

---

## 2. Metas, Não-Metas e Restrições

- **Metas:**
  - Integrar o motor `OpenVinoReranker` em `src/epidemai/openvino_reranker.py` de forma desacoplada e com carregamento preguiçoso (*lazy*), utilizando a biblioteca nativa `openvino.Core` já presente no ambiente.
  - Disponibilizar `rerank_engine = "openvino"` configurável via `Settings.rerank_engine` (com `"cross-encoder"` mantido como alternativa suportada).
  - Incluir utilitário reproduzível de exportação/calibração PT-BR (`src/epidemai/openvino_export.py`).
  - Remover completamente o ColBERT (`src/epidemai/colbert.py`, `tests/test_colbert.py`, parâmetros `colbert_model`, `colbert_batch` e referências em `retrieval.py` e `config.py`).
  - Adicionar `data/models/` ao `.gitignore` para não versionar binários pesados de pesos (~105 MB) no histórico Git.
- **Não-Metas:**
  - Não instalar `optimum-intel` no ambiente principal de produção (a inferência roda 100% no runtime C++ nativo do OpenVINO, evitando conflitos de versão do `transformers`).
  - Não alterar contratos de dados HTTP / `SearchHit`.
- **Restrições:**
  - Zero perda de acurácia nos 19 casos ativos: Success@3 (89,5%), Success@5 (94,7%) e Contexto Ouro (84,2%).
  - Manter todos os testes unitários e de integração verdes.

---

## 3. Arquitetura e Decisões de Componentes

### 3.1. `OpenVinoReranker` (`src/epidemai/openvino_reranker.py`)
- Wrapper com interface compatível: `predict(pares: list[tuple[str, str]], batch_size: int) -> np.ndarray`.
- Utiliza `openvino.Core()` para compilar o modelo com `INFERENCE_NUM_THREADS = self.threads` (respeitando `EPIDEMAI_TORCH_THREADS=4`).
- Carrega o tokenizador via `transformers.AutoTokenizer` nativo.
- Possui método `status() -> dict` refletindo estado de carga, precisão INT8 e modelo.

### 3.2. Configuração (`src/epidemai/config.py`)
- Motores válidos: `{"cross-encoder", "openvino"}`.
- `openvino_model_dir`: caminho para o diretório do modelo quantizado (default `data/models/unicamp-dl--mMiniLM-L6-v2-pt-v2-openvino-int8`).
- Fallback seguro: se `rerank_engine == "openvino"` e o diretório/arquivo `.xml` não existir em disco, emite log e chaveia para `"cross-encoder"` (PyTorch).

### 3.3. Limpeza do ColBERT
- Exclusão de `src/epidemai/colbert.py` e `tests/test_colbert.py`.
- Remoção de `_colbert()` e `_pontuar_colbert()` em `src/epidemai/retrieval.py`.
- Remoção de `colbert_model` e `colbert_batch` de `src/epidemai/config.py`.

---

## 4. Plano de Verificação

1. **Testes Unitários:**
   - Criação de `tests/test_openvino.py` testando carga preguiçosa, inferência mockada, formato de saída e status.
   - Atualização de `tests/test_config.py` validando os novos motores (`cross-encoder` e `openvino`) e rejeição de motores inválidos.
2. **Exportação do Modelo PT-BR:**
   - Execução do exportador para gerar `openvino_model_int8.xml` e `.bin` em `data/models/unicamp-dl--mMiniLM-L6-v2-pt-v2-openvino-int8/`.
3. **Verificação de Regressão e Desempenho:**
   - Rodar o pipeline com `rerank_engine = "openvino"` sobre os 19 casos ativos e comprovar latência ~630 ms (ou ~400 ms com pool 20) e zero perdas.
   - Suíte de testes completa verde.
