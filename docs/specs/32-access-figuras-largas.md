# 32 — IEEE Access: figuras largas em `figure*` (inclui a Fig. 6) (P0) — [x] feito

## Objetivo

Impedir que figuras de largura de página invadam a coluna vizinha em `docs/hmc-paper-access/`.

## Fatos

- `ieeeaccess`: `\columnwidth` = 85,3 mm (~242 pt); `\textwidth` = 177,5 mm (~503 pt).
- Oito figuras usam `\textwidth` (ou fração) dentro de `figure` (coluna única): `body.tex` ~758
  (Fig. 1, 0,6), ~984 (**Fig. 6, CD**, 0,9), ~1102, ~1349, ~1723, ~1854, ~1866, ~1907.
- Overfull no log: 212 pt (Figs. 3 e 6), 262 pt (Figs. 4, 5, decomposição, structure).
- `figures/fig6_cd_diagram.pdf` tem 445×193 pt; em 503 pt escala 1,13×.

## Passos

1. `figure` → `figure*` nas figuras com `\textwidth`; manter `[t]`.
2. Fig. 1: `figure*` ou `width=\columnwidth`, o que deixar o texto interno ≥ 6 pt.
3. Compilar (ciclo manual), renderizar as páginas afetadas e inspecionar.

## Checklist

- [x] nenhum `Overfull` ligado a figuras no `main.log`
- [x] Fig. 6 inteira e legível (agora p. 11, largura de página)
- [x] sem página em branco criada por `figure*`; `\ref` coerentes

## Resultado

7 figuras → `figure*`; Fig. 1 (SOTA) → `width=\columnwidth`. Overfull 72 → 66; páginas 23 → 24.
