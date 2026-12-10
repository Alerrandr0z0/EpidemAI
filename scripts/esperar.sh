#!/usr/bin/env bash
# esperar.sh <url> <segundos> <rotulo>
#
# Espera um endpoint responder 2xx e sai 1 se estourar o prazo.
#
# Existe porque os alvos do make diziam "espere ~2 min" e seguiam em frente
# sem checar. Quem rodava `make subir` e ia direto ao navegador pegava o
# serviço ainda carregando, e o sintoma era indistinguível de um serviço
# quebrado. Aqui o make para até estar pronto, ou falha dizendo há quanto
# tempo espera.
#
# Checa o CÓDIGO HTTP, não só "o curl respondeu": um 404 do FastAPI também
# faz o curl sair 0, e seria falso positivo.

url="${1:?uso: esperar.sh <url> <segundos> <rotulo>}"
limite="${2:-120}"
rotulo="${3:-serviço}"

printf "  %s: aguardando prontidão " "$rotulo"
for ((i = 0; i < limite; i++)); do
  code=$(curl --noproxy '*' -s -o /dev/null -w '%{http_code}' --max-time 2 "$url" 2>/dev/null || echo 000)
  case "$code" in
    2*)
      printf " pronto em %ss\n" "$i"
      exit 0
      ;;
  esac
  sleep 1
  ((i % 15 == 14)) && printf "."
done

printf " NÃO ficou pronto em %ss\n" "$limite"
# Dica específica: o log é o que diz se travou carregando modelo ou morreu.
[ -f /tmp/epidemai-llm.log ] && { [ "$rotulo" = "gwenedeg" ] || [ "$rotulo" = "llama-server" ] || [ "$rotulo" = "LiteRT-LM" ]; } \
  && printf "  último do log: %s\n" "$(tail -1 /tmp/epidemai-llm.log)"
[ -f /tmp/epidemai.log ] && [ "$rotulo" = "EpidemAI" ] \
  && printf "  último do log: %s\n" "$(tail -1 /tmp/epidemai.log)"
exit 1
