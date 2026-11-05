# Experimentos exploratórios de qualidade

## OpenVINO

`data/sweep/openvino_variantes_exploratorio_2026-11-03.json` contém amostras
brutas de uma execução exploratória: uma pergunta de SRAG e oito documentos
obtidos do índice local, três inferências por variante, afinidade 0,2,4,6.
O arquivo registra o SHA-256 dos pares de entrada. Todas as variantes
preservaram o ranking nessa amostra. Isso **não** comprova equivalência de
evidência clínica, nem benefício de latência: falta repetir em ordens AB/BA,
com entradas preservadas e conjunto clínico revisado. Nenhuma variante foi
promovida como padrão com base nesses resultados. O cache foi medido apenas
numa inicialização na primeira execução. Uma segunda execução independente
está em `data/sweep/openvino_variantes_exploratorio_repeticao_2026-11-03.json`;
nela o cache foi criado e depois reutilizado em uma segunda compilação, e os
scores de cada repetição foram preservados. A ordem das variantes continuou
fixa, portanto as duas execuções ainda não constituem um experimento AB/BA.

## Memray

Foi executado Memray com pilhas nativas sobre um worker, duas perguntas e
uma repetição, usando índice e modelos locais. `memray stats` relatou
11.746.985 alocações, 6,984 GB alocados ao longo da execução e pico de
1,859 GB. Os acumulados de alocação não representam memória simultânea. O
perfil binário foi gerado em `/tmp/opencode/epidemai-memray-worker.bin`;
é temporário e não substitui um artefato de benchmark arquivado. Não foi
inferida fragmentação de memória nem proposta troca de alocador.
