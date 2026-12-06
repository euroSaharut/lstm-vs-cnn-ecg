# Per-lead normalisation statistics

Computed on the **filtered training set only** (folds 1-8) and applied unchanged to val and test. Units: mV.

| Lead | mean | std |
|---|---|---|
| I | -0.00006 | 0.14639 |
| II | -0.00005 | 0.14518 |
| III | +0.00000 | 0.13776 |
| AVR | +0.00005 | 0.12850 |
| AVL | -0.00003 | 0.12221 |
| AVF | -0.00002 | 0.12105 |
| V1 | +0.00002 | 0.20630 |
| V2 | -0.00007 | 0.31955 |
| V3 | -0.00006 | 0.30823 |
| V4 | -0.00006 | 0.27579 |
| V5 | -0.00007 | 0.24331 |
| V6 | -0.00013 | 0.19539 |

## After standardisation (per-lead range over the 12 leads)

| Split | mean | std |
|---|---|---|
| train | -0.000 .. +0.000 | 1.000 .. 1.000 |
| val | -0.000 .. +0.001 | 0.944 .. 0.990 |
| test | -0.000 .. +0.001 | 0.967 .. 1.001 |
