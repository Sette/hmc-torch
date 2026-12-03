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
3. [ ] Rodar `seq_FUN` e `seq_GO` na GPU **depois** da fila do spec 30 (rodar junto já derrubou
   o `bce` por falta de memória).
4. [ ] Controle de capacidade do MLP no `seq_GO` (acima), na GPU, depois da fila.
5. [ ] Conferir a paridade com o grid; preencher a tabela abaixo; atualizar o spec 30.

## Resultado

(a preencher)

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
