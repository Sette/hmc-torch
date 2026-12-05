# 33 — IEEE Access: tabelas de coluna única que estouram (P0) — [x] feito

## Objetivo

Fazer as tabelas de coluna única caberem em `\columnwidth`.

## Fatos

- Seis `table` estouram: `body.tex` ~571, ~1004, ~1153, ~1794, ~1821, ~1991 (29 a 150 pt).
- `\textbf` é redefinido no preâmbulo (a classe o quebra com `$x$`/`\texttt`); não desfazer.

## Passos

1. Por tabela: `\resizebox{\columnwidth}{!}{}` se o corpo ficar ≥ 6 pt; senão `\footnotesize`/
   `\scriptsize` + `\tabcolsep` menor; se não couber, promover a `table*`.
2. Compilar e inspecionar cada uma.

## Checklist

- [x] nenhum `Overfull` de tabela no log
- [x] corpo das tabelas ≥ 6 pt; negrito das células intacto

## Resultado

`\resizebox{\columnwidth}{!}{}` em 4 tabelas (escala 0,83–0,89: estatísticas dos datasets, AUPRC global, tempos, decomposição 3×2); `table*` nas 2 mais largas (ablação de inferência e ESM-2). Overfull 66 → 60.
