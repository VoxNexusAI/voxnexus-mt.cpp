# Summary

24 sessions, 864 cells, 0 failed cells, 6 cells replaced after a connection failure.

## Wall time per request, model / voxnexus-mt (> 1: slower than ours)

| model | Pixel 10 (Tensor G5) | SM-A346N (MT6877) | SM-F721U (SM8475) | SM-S921U (SM8650) | geomean |
|---|---:|---:|---:|---:|---:|
| NLLB-200-distilled-600M | 1.01 | 0.91 | 0.83 | 0.87 | 0.90 |
| NLLB-200-1.3B | 2.35 | 2.27 | 1.90 | 2.07 | 2.14 |
| PLaMo-3-Translate-0.8B | 2.95 | 2.73 | 3.09 | 3.03 | 2.95 |
| MiLMMT-46-1B-v1.0 | 3.26 | 3.32 | 2.85 | 3.02 | 3.11 |
| Gemma-3-1B-IT QAT | 6.78 | 4.86 | 5.06 | 5.20 | 5.43 |
| HY-MT2-1.8B | 6.00 | 5.94 | 5.93 | 6.10 | 5.99 |
| Index-Translate-2B | 7.44 | 6.63 | 7.29 | 7.28 | 7.15 |
| Qwen3.5-2B | 7.80 | 7.10 | 7.72 | 7.77 | 7.59 |
| GemmaX2-28-2B-v0.2 | 9.21 | 9.18 | 9.65 | 9.47 | 9.37 |
| Tower-Plus-2B | 9.81 | 9.58 | 10.04 | 9.86 | 9.82 |
| PLaMo-3-Translate-2B | 9.91 | 9.56 | 10.53 | 10.10 | 10.02 |
| HY-MT2-1.8B 1.25-bit | 10.56 | 9.34 | 9.55 | 11.29 | 10.16 |

## Time to first token, model / voxnexus-mt

| model | Pixel 10 (Tensor G5) | SM-A346N (MT6877) | SM-F721U (SM8475) | SM-S921U (SM8650) | geomean |
|---|---:|---:|---:|---:|---:|
| NLLB-200-distilled-600M | 0.54 | 0.59 | 0.52 | 0.54 | 0.55 |
| NLLB-200-1.3B | 1.49 | 1.62 | 1.46 | 1.52 | 1.52 |
| PLaMo-3-Translate-0.8B | 2.32 | 2.21 | 2.23 | 2.30 | 2.27 |
| MiLMMT-46-1B-v1.0 | 2.34 | 2.43 | 2.35 | 2.43 | 2.39 |
| Gemma-3-1B-IT QAT | 2.71 | 2.70 | 2.67 | 2.68 | 2.69 |
| HY-MT2-1.8B | 4.93 | 5.07 | 4.89 | 4.98 | 4.97 |
| Index-Translate-2B | 5.82 | 5.80 | 5.78 | 5.77 | 5.79 |
| Qwen3.5-2B | 5.72 | 5.90 | 5.67 | 5.86 | 5.79 |
| GemmaX2-28-2B-v0.2 | 5.93 | 6.13 | 5.97 | 6.07 | 6.02 |
| Tower-Plus-2B | 7.30 | 7.43 | 7.32 | 7.35 | 7.35 |
| PLaMo-3-Translate-2B | 9.09 | 8.93 | 8.91 | 9.02 | 8.99 |
| HY-MT2-1.8B 1.25-bit | 17.77 | 12.92 | 15.55 | 17.05 | 15.71 |

## Generation rate, voxnexus-mt / model (> 1: ours faster)

| model | Pixel 10 (Tensor G5) | SM-A346N (MT6877) | SM-F721U (SM8475) | SM-S921U (SM8650) | geomean |
|---|---:|---:|---:|---:|---:|
| NLLB-200-distilled-600M | 1.90 | 1.66 | 1.51 | 1.63 | 1.67 |
| NLLB-200-1.3B | 3.56 | 3.09 | 2.76 | 3.10 | 3.12 |
| PLaMo-3-Translate-0.8B | 3.23 | 2.98 | 3.46 | 3.37 | 3.26 |
| MiLMMT-46-1B-v1.0 | 4.13 | 4.21 | 3.37 | 3.64 | 3.82 |
| Gemma-3-1B-IT QAT | 9.27 | 6.55 | 6.63 | 6.95 | 7.27 |
| HY-MT2-1.8B | 7.45 | 7.49 | 7.46 | 7.72 | 7.53 |
| Index-Translate-2B | 9.07 | 7.88 | 8.88 | 8.93 | 8.67 |
| Qwen3.5-2B | 8.99 | 8.00 | 8.97 | 9.05 | 8.74 |
| GemmaX2-28-2B-v0.2 | 11.26 | 11.54 | 11.95 | 11.81 | 11.64 |
| Tower-Plus-2B | 11.51 | 11.62 | 12.14 | 11.98 | 11.81 |
| PLaMo-3-Translate-2B | 10.13 | 9.72 | 11.16 | 10.44 | 10.35 |
| HY-MT2-1.8B 1.25-bit | 8.10 | 8.26 | 7.75 | 9.51 | 8.38 |

## Generation rate, conservative: voxnexus-mt / the decoder step of the model alone

| model | Pixel 10 (Tensor G5) | SM-A346N (MT6877) | SM-F721U (SM8475) | SM-S921U (SM8650) | geomean |
|---|---:|---:|---:|---:|---:|
| NLLB-200-distilled-600M | 1.74 | 1.55 | 1.40 | 1.45 | 1.53 |
| NLLB-200-1.3B | 3.36 | 2.95 | 2.63 | 2.87 | 2.94 |
| PLaMo-3-Translate-0.8B | 3.14 | 2.89 | 3.36 | 3.27 | 3.16 |
| MiLMMT-46-1B-v1.0 | 4.00 | 4.06 | 3.26 | 3.52 | 3.69 |
| Gemma-3-1B-IT QAT | 9.02 | 6.34 | 6.43 | 6.75 | 7.06 |
| HY-MT2-1.8B | 7.16 | 7.21 | 7.20 | 7.41 | 7.24 |
| Index-Translate-2B | 8.80 | 7.63 | 8.62 | 8.66 | 8.42 |
| Qwen3.5-2B | 8.74 | 7.77 | 8.74 | 8.80 | 8.50 |
| GemmaX2-28-2B-v0.2 | 10.95 | 11.21 | 11.63 | 11.48 | 11.32 |
| Tower-Plus-2B | 11.20 | 11.28 | 11.81 | 11.65 | 11.48 |
| PLaMo-3-Translate-2B | 9.86 | 9.46 | 10.87 | 10.16 | 10.07 |
| HY-MT2-1.8B 1.25-bit | 7.78 | 7.96 | 7.48 | 9.15 | 8.07 |

## Peak PSS, model / voxnexus-mt

| model | Pixel 10 (Tensor G5) | SM-A346N (MT6877) | SM-F721U (SM8475) | SM-S921U (SM8650) | geomean |
|---|---:|---:|---:|---:|---:|
| NLLB-200-distilled-600M | 1.79 | 1.76 | 1.77 | 1.78 | 1.78 |
| NLLB-200-1.3B | 2.91 | 2.87 | 2.84 | 2.90 | 2.88 |
| PLaMo-3-Translate-0.8B | 1.30 | 1.28 | 1.28 | 1.31 | 1.29 |
| MiLMMT-46-1B-v1.0 | 1.58 | 1.55 | 1.56 | 1.57 | 1.56 |
| Gemma-3-1B-IT QAT | 2.11 | 2.08 | 2.09 | 2.12 | 2.10 |
| HY-MT2-1.8B | 2.32 | 2.29 | 2.30 | 2.30 | 2.30 |
| Index-Translate-2B | 2.59 | 2.52 | 2.53 | 2.56 | 2.55 |
| Qwen3.5-2B | 2.59 | 2.53 | 2.52 | 2.55 | 2.55 |
| GemmaX2-28-2B-v0.2 | 3.49 | 3.33 | 3.42 | 3.44 | 3.42 |
| Tower-Plus-2B | 3.50 | 3.37 | 3.42 | 3.45 | 3.43 |
| PLaMo-3-Translate-2B | 3.62 | 3.36 | 3.35 | 3.46 | 3.45 |
| HY-MT2-1.8B 1.25-bit | 1.14 | 1.14 | 1.14 | 1.18 | 1.15 |

## Generation rate (tokens/s), median over the inputs

| model | Pixel 10 (Tensor G5) | SM-A346N (MT6877) | SM-F721U (SM8475) | SM-S921U (SM8650) |
|---|---:|---:|---:|---:|
| voxnexus-mt 0.6B (ours) | 130.3 | 60.2 | 60.5 | 130.5 |
| NLLB-200-distilled-600M | 68.9 | 37.8 | 39.8 | 84.4 |
| NLLB-200-1.3B | 36.3 | 20.3 | 22.1 | 44.4 |
| PLaMo-3-Translate-0.8B | 41.3 | 20.7 | 17.5 | 38.9 |
| MiLMMT-46-1B-v1.0 | 31.5 | 14.5 | 18.0 | 36.4 |
| Gemma-3-1B-IT QAT | 14.1 | 9.2 | 9.2 | 18.4 |
| HY-MT2-1.8B | 17.8 | 8.3 | 8.1 | 16.4 |
| Index-Translate-2B | 14.4 | 7.7 | 6.9 | 14.3 |
| Qwen3.5-2B | 14.1 | 7.6 | 6.8 | 14.1 |
| GemmaX2-28-2B-v0.2 | 11.7 | 5.3 | 5.1 | 11.1 |
| Tower-Plus-2B | 11.5 | 5.3 | 5.0 | 10.8 |
| PLaMo-3-Translate-2B | 12.8 | 6.2 | 5.5 | 12.4 |
| HY-MT2-1.8B 1.25-bit | 16.5 | 7.5 | 7.8 | 13.2 |

## Peak PSS (MiB), largest over the inputs

| model | Pixel 10 (Tensor G5) | SM-A346N (MT6877) | SM-F721U (SM8475) | SM-S921U (SM8650) |
|---|---:|---:|---:|---:|
| voxnexus-mt 0.6B (ours) | 506 | 519 | 520 | 514 |
| NLLB-200-distilled-600M | 928 | 932 | 933 | 938 |
| NLLB-200-1.3B | 1515 | 1537 | 1526 | 1533 |
| PLaMo-3-Translate-0.8B | 658 | 675 | 671 | 671 |
| MiLMMT-46-1B-v1.0 | 796 | 814 | 810 | 810 |
| Gemma-3-1B-IT QAT | 1055 | 1068 | 1064 | 1073 |
| HY-MT2-1.8B | 1157 | 1168 | 1165 | 1163 |
| Index-Translate-2B | 1301 | 1307 | 1303 | 1301 |
| Qwen3.5-2B | 1300 | 1308 | 1309 | 1301 |
| GemmaX2-28-2B-v0.2 | 1748 | 1738 | 1756 | 1750 |
| Tower-Plus-2B | 1749 | 1756 | 1757 | 1751 |
| PLaMo-3-Translate-2B | 1812 | 1788 | 1802 | 1788 |
| HY-MT2-1.8B 1.25-bit | 572 | 584 | 581 | 601 |

## Output length relative to the FLORES reference (characters)

Wall time grows with the length of the output. A model that leaves out sentences finishes sooner; generation rate and time to first token do not depend on it.

| model | median | lowest | inputs below 0.7 |
|---|---:|---:|---:|
| voxnexus-mt 0.6B (ours) | 0.91 | 0.86 | 0 of 6 |
| NLLB-200-distilled-600M | 0.68 | 0.42 | 3 of 6 |
| NLLB-200-1.3B | 0.80 | 0.53 | 1 of 6 |
| PLaMo-3-Translate-0.8B | 0.99 | 0.86 | 0 of 6 |
| MiLMMT-46-1B-v1.0 | 0.92 | 0.84 | 0 of 6 |
| Gemma-3-1B-IT QAT | 0.92 | 0.79 | 0 of 6 |
| HY-MT2-1.8B | 0.93 | 0.83 | 0 of 6 |
| Index-Translate-2B | 0.94 | 0.82 | 0 of 6 |
| Qwen3.5-2B | 1.02 | 0.85 | 0 of 6 |
| GemmaX2-28-2B-v0.2 | 0.96 | 0.85 | 0 of 6 |
| Tower-Plus-2B | 1.04 | 0.80 | 0 of 6 |
| PLaMo-3-Translate-2B | 1.03 | 0.84 | 0 of 6 |
| HY-MT2-1.8B 1.25-bit | 0.94 | 0.87 | 0 of 6 |

## Measured speed calls that ended with the frequency cap below 95% of the maximum

Every call starts on a cool core; a long call can still heat it until the kernel lowers the cap.

| model | Pixel 10 (Tensor G5) | SM-A346N (MT6877) | SM-F721U (SM8475) | SM-S921U (SM8650) |
|---|---:|---:|---:|---:|
| voxnexus-mt 0.6B (ours) | 7% | 0% | 3% | 1% |
| NLLB-200-distilled-600M | 3% | 0% | 0% | 0% |
| NLLB-200-1.3B | 8% | 0% | 3% | 0% |
| PLaMo-3-Translate-0.8B | 31% | 0% | 17% | 6% |
| MiLMMT-46-1B-v1.0 | 25% | 0% | 8% | 3% |
| Gemma-3-1B-IT QAT | 25% | 0% | 3% | 25% |
| HY-MT2-1.8B | 53% | 0% | 25% | 19% |
| Index-Translate-2B | 28% | 0% | 17% | 22% |
| Qwen3.5-2B | 28% | 0% | 47% | 17% |
| GemmaX2-28-2B-v0.2 | 50% | 0% | 22% | 11% |
| Tower-Plus-2B | 53% | 0% | 50% | 17% |
| PLaMo-3-Translate-2B | 22% | 0% | 53% | 14% |
| HY-MT2-1.8B 1.25-bit | 58% | 0% | 6% | 22% |

## Model files

| model | runtime | file MiB | output / embedding tensor type |
|---|---|---:|---|
| voxnexus-mt 0.6B (ours) | voxnexus | 346 | token_embd.weight: Q4_0 |
| PLaMo-3-Translate-0.8B | voxnexus | 522 | output.weight: Q6_K, token_embd.weight: Q4_0 |
| PLaMo-3-Translate-2B | voxnexus | 1620 | output.weight: Q6_K, token_embd.weight: Q4_0 |
| Gemma-3-1B-IT QAT | voxnexus | 957 | token_embd.weight: F16 |
| HY-MT2-1.8B 1.25-bit | stq1_0 | 440 |  |
| HY-MT2-1.8B | voxnexus | 1027 | token_embd.weight: Q6_K |
| Index-Translate-2B | voxnexus | 1147 | token_embd.weight: Q6_K |
| Qwen3.5-2B | voxnexus | 1147 | token_embd.weight: Q6_K |
| Tower-Plus-2B | voxnexus | 1554 | token_embd.weight: Q6_K |
| GemmaX2-28-2B-v0.2 | voxnexus | 1554 | token_embd.weight: Q6_K |
| MiLMMT-46-1B-v1.0 | voxnexus | 687 | token_embd.weight: Q8_0 |
| NLLB-200-distilled-600M | ort | 662 |  |
| NLLB-200-1.3B | ort | 1115 |  |
