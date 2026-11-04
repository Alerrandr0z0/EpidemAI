#!/usr/bin/env bash
# tools/dev_chat_ui.sh — Inicia o SRAGFront no modo Chat Standalone conectado direto ao EpidemAI
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAIZ="$(cd "$DIR/.." && pwd)"
FRONT_DIR="${SRAGFRONT:-$(cd "$RAIZ/../PET-SRAG/SRAGFront" 2>/dev/null && pwd)}"

if [ -z "$FRONT_DIR" ] || [ ! -d "$FRONT_DIR" ]; then
    echo "Erro: diretório do SRAGFront não encontrado." >&2
    echo "Esperado em: $RAIZ/../PET-SRAG/SRAGFront" >&2
    echo "Defina a variável SRAGFRONT se o repositório estiver em outro local." >&2
    exit 1
fi

if [ ! -f "$FRONT_DIR/vite.chat.config.ts" ]; then
    echo "Erro: $FRONT_DIR/vite.chat.config.ts não encontrado." >&2
    exit 1
fi

AUTO_SUBIR="${AUTO_SUBIR:-1}"

if [ "$AUTO_SUBIR" = "1" ]; then
    echo "Verificando se o LiteRT-LM está no ar em http://127.0.0.1:8081..."
    if ! curl -s --max-time 2 http://127.0.0.1:8081/v1/models >/dev/null 2>&1; then
        echo "  LiteRT-LM não estava ativo em :8081. Subindo automaticamente..."
        make -C "$RAIZ" --no-print-directory llm
    fi

    echo "Verificando se o EpidemAI está no ar em http://127.0.0.1:8002..."
    if ! curl -s --max-time 2 http://127.0.0.1:8002/health >/dev/null 2>&1; then
        echo "  EpidemAI não estava ativo em :8002. Subindo automaticamente..."
        make -C "$RAIZ" --no-print-directory serve
    fi
fi

echo "EpidemAI conectado com sucesso!"
echo "Iniciando SRAGFront (Chat Standalone) na porta 5174..."
echo "Acesse no navegador: http://localhost:5174/assistente (ou http://localhost:5174/chat)"
echo ""

cd "$FRONT_DIR"
# Se existir cache do vite gerado por container (root), limpa para o usuário local
if [ -d "node_modules/.vite" ] && [ ! -w "node_modules/.vite" ]; then
    rm -rf node_modules/.vite 2>/dev/null || true
fi

exec npx vite --config vite.chat.config.ts
