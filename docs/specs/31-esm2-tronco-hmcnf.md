# 31 — ESM-2: H-MLCL+H-KNN e DepthCal sobre o tronco do HMCN-F (P2)

## Objetivo

Saber se o ganho do pipeline completo (H-MLCL + H-KNN + DepthCal) se soma ao da arquitetura. No
[spec 29](29-esm2-comparacao-metodos.md) o HMCN-F (reimplementação nossa) supera o nosso MLP
(0,5432 contra 0,5279 no `seq_FUN`; 0,6154 contra 0,6011 no `seq_GO`); no
[spec 30](30-esm2-todos-os-metodos.md) o H-MLCL+H-KNN dá +0,008 sobre o MLP. Falta medir o
mesmo bloco em cima do HMCN-F.

## Fatos a usar

- O H-MLCL+H-KNN **não usa os embeddings do tronco**: treina um projetor contrastivo à parte,
  sobre as features de entrada, e mistura as suas probabilidades (cosseno com protótipos e kNN)
  com as **pontuações** do tronco (`run_sr_gae_sota._fit_proto_and_knn_blend`). Trocar o MLP pelo
  HMCN-F só muda a origem das pontuações; o método, a grade de mistura e as escolhas na
  validação ficam iguais (`_variant` é reutilizada sem alteração).
- Hiperparâmetros e épocas do tronco vêm do grid do HMCN-F
  (`output/protein_lm_baselines/grid/<dataset>_hmcnf.json`): `seq_FUN` hmcnf_hidden 384,
  `seq_GO` 192, lr 1e-4, dropout 0,7, BCE, refit em treino + validação.
- O HMCN-F continua sendo **reimplementação nossa, sem paridade com o paper** (spec 29).

## Experimento

`experiments/run_hmcnf_sr_gae.py`, executado por `run_with_esm2.py`:

| braço | o que é |
|---|---|
| HMCN-F + rec. | referência; deve repetir o grid (verificação de paridade, impressa por seed) |
| HMCN-F + H-MLCL+H-KNN (SR-GAE) | pontuações do HMCN-F misturadas com protótipos SR-GAE e kNN |
| + DepthCal | liga/desliga escolhido na validação |
| controle | os mesmos protótipos, mas aleatórios |

3 seeds (0, 42, 123), desvio com ddof = 1, AUPRC micro. Saída em
`output/protein_lm_methods/hmcnf_sr_gae/<dataset>.json`.

## Critério de leitura (definido antes de rodar)

- O bloco "soma" se HMCN-F + H-MLCL+H-KNN superar o HMCN-F por mais de 1 desvio-padrão nos
  dois datasets; senão, reportar como resultado nulo (o ganho do MLP vinha de ele ser mais fraco).
- Protótipos SR-GAE contam como vantagem sobre o controle aleatório só com diferença > 1 desvio.
- Nenhuma afirmação de SOTA; ler junto com a regra de redação do spec 29 (features ESM-2).

## Passos

1. [x] Script `run_hmcnf_sr_gae.py` escrito (reusa `_variant`, `hmcnf_model_fn`, `_fit`).
2. [x] Teste de fumaça em CPU (2 épocas, `seq_FUN`, 3 seeds): fluxo completo roda e grava o JSON. Os valores com 2 épocas não valem (0,29 contra 0,54 do grid); a paridade só se confere na rodada completa.
3. [x] Rodar `seq_FUN` e `seq_GO` na GPU (RTX 3060, 2026-12-03, 20:39-22:02). Tempo medido: `seq_FUN` 1235 s (~7 min por seed), `seq_GO` 3746 s (~21 min por seed).
4. [x] Controle de capacidade do MLP no `seq_GO` rodado (`output/protein_lm_methods/mlp_size/seq_GO.json`): 3,6 M / 6,4 M / 14,8 M de parâmetros → 0,589 / 0,589 / 0,593 contra 0,6148 do HMCN-F (ver seção abaixo).
5. [x] Paridade conferida (HMCN-F = grid nas 6 seeds, diferença 0,0000); tabela abaixo preenchida. O spec 30 não cita este experimento; nada a atualizar lá.

## Resultado

AUPRC micro, reconciliado, teste, 3 seeds (0, 42, 123), média ± desvio (ddof = 1). Fonte:
`output/protein_lm_methods/hmcnf_sr_gae/{seq_FUN,seq_GO}.json`.

| braço | seq_FUN | seq_GO |
|---|---|---|
| HMCN-F + rec. (= grid) | 0,5432 ± 0,0012 | 0,6148 ± 0,0003 |
| + H-MLCL+H-KNN (SR-GAE) | 0,5473 ± 0,0005 | 0,6164 ± 0,0004 |
| + DepthCal | 0,5473 ± 0,0010 | 0,6154 ± 0,0005 |
| controle: protótipos aleatórios | 0,5472 ± 0,0011 | 0,6178 ± 0,0006 |

Leitura pelo critério definido antes de rodar:
- **Blend vs HMCN-F:** +0,0041 (`seq_FUN`) e +0,0016 (`seq_GO`), ambos acima de 1 desvio-padrão; pela
  letra da regra, o blend "soma", mas o ganho é de apenas 0,002-0,004 AUPRC.
- **SR-GAE vs aleatório: sem vantagem.** `seq_FUN` empata (0,5473 vs 0,5472); `seq_GO` o aleatório fica
  **acima** (0,6178 vs 0,6164, diferença de ~2 desvios a favor do controle). Resultado nulo para o SR-GAE.
- **Causa provável (verificada no JSON):** a validação escolheu `gamma_proto = 0,0` em todas as seeds
  e nos dois braços (SR-GAE e aleatório), ou seja, o termo dos protótipos recebeu peso zero. O ganho vem
  só do componente kNN (`beta = 0,15`, `k = 15`, `temp = 0,08` na seed 0). Isso explica por que SR-GAE e
  aleatório são equivalentes.
- **DepthCal:** não acrescenta nada ao blend (igual em `seq_FUN`, abaixo em `seq_GO`).
- **Paridade:** HMCN-F reproduz o grid exatamente nas 6 seeds (ex.: 0,6147 vs 0,6147 em `seq_GO` seed 0).
- Nenhuma afirmação de SOTA; leitura junto com a regra de redação do spec 29.

## Controle de capacidade (MLP pequeno no `seq_GO`)

Parâmetros: MLP hidden 9000 = 129,8 M; hidden 4500 = 44,6 M; HMCN-F (192 por nível) = 5,7 M.
Para separar arquitetura de tamanho, rodar o **MLP + BCE + rec.** com hidden 600 (3,6 M), 1000
(6,4 M, o mais próximo do HMCN-F) e 2000 (14,8 M) no `seq_GO`, lr 1e-4 e dropout 0,7 (o melhor
do grid), mesmo protocolo e 3 seeds. Leitura, definida antes de rodar:
- se o MLP de ~6 M chegar a menos de 1 desvio do HMCN-F (0,6148), a vantagem era do tamanho;
- se ficar abaixo por mais de 1 desvio, a vantagem é da arquitetura (global + local por nível);
- reportar a curva tamanho × AUPRC; é ela que entra no texto, não só um ponto.
No `seq_FUN` o grid já é plano; não precisa de controle novo.

## Riscos

- Com HMCN-F de 192 unidades no `seq_GO` e projetor de 9000 unidades de entrada, o tempo por
  seed deve ficar perto do da `sr_gae_paired` (~35 min por dataset no MLP); a estimativa não
  foi medida com o HMCN-F.
- Se a paridade com o grid falhar (AUPRC da referência ≠ grid por mais que ruído de GPU), parar e
  investigar antes de interpretar o resto.
