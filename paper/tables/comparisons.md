**Paired comparisons of success (x − y). b/c: tasks only x / only y solved. Exact McNemar p; Holm adjustment within each family and model; bold: adjusted p < 0.05.**

| Family | Model | Comparison | n | Diff | 95% CI | b/c | p | p (Holm) |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|
| Single agent vs pipeline | qwen3-8b | single-clean − clean-D0 | 30 | +0.17 | [-0.01, +0.32] | 6/1 | 0.125 | 0.125 |
| Fault vs its clean run | qwen3-8b | F1-D0 − clean-D0 | 30 | -0.30 | [-0.48, -0.09] | 1/10 | 0.012 | 0.117 |
| Fault vs its clean run | qwen3-8b | F1-D1 − clean-D1 | 30 | -0.17 | [-0.39, +0.08] | 5/10 | 0.302 | 1.000 |
| Fault vs its clean run | qwen3-8b | F1-D2 − clean-D2 | 30 | -0.07 | [-0.27, +0.14] | 4/6 | 0.754 | 1.000 |
| Fault vs its clean run | qwen3-8b | F1-D2R − clean-D2R | 30 | -0.40 | [-0.58, -0.20] | 0/12 | 0.001 | **0.009** |
| Fault vs its clean run | qwen3-8b | F1-D3 − clean-D3 | 30 | -0.43 | [-0.61, -0.20] | 1/14 | 0.001 | **0.016** |
| Fault vs its clean run | qwen3-8b | F2-D0 − clean-D0 | 30 | -0.30 | [-0.48, -0.09] | 1/10 | 0.012 | 0.117 |
| Fault vs its clean run | qwen3-8b | F2-D1 − clean-D1 | 30 | -0.40 | [-0.58, -0.18] | 1/13 | 0.002 | **0.026** |
| Fault vs its clean run | qwen3-8b | F2-D2 − clean-D2 | 30 | -0.20 | [-0.40, +0.03] | 3/9 | 0.146 | 1.000 |
| Fault vs its clean run | qwen3-8b | F2-D2R − clean-D2R | 30 | -0.37 | [-0.55, -0.15] | 1/12 | 0.003 | **0.041** |
| Fault vs its clean run | qwen3-8b | F2-D3 − clean-D3 | 30 | -0.57 | [-0.73, -0.36] | 0/17 | 0.000 | **0.000** |
| Fault vs its clean run | qwen3-8b | F3-D0 − clean-D0 | 30 | +0.10 | [-0.12, +0.30] | 7/4 | 0.549 | 1.000 |
| Fault vs its clean run | qwen3-8b | F4-D0 − clean-D0 | 23 | -0.43 | [-0.63, -0.21] | 0/10 | 0.002 | **0.026** |
| Fault vs its clean run | qwen3-8b | F4-D1 − clean-D1 | 26 | -0.46 | [-0.65, -0.24] | 0/12 | 0.001 | **0.009** |
| Fault vs its clean run | qwen3-8b | F4-D2 − clean-D2 | 25 | -0.16 | [-0.39, +0.09] | 3/7 | 0.344 | 1.000 |
| Fault vs its clean run | qwen3-8b | F4-D2R − clean-D2R | 21 | -0.10 | [-0.31, +0.14] | 2/4 | 0.688 | 1.000 |
| Fault vs its clean run | qwen3-8b | F4-D3 − clean-D3 | 23 | -0.22 | [-0.43, +0.04] | 2/7 | 0.180 | 1.000 |
| Fault vs its clean run | qwen3-8b | S-F1-D0 − S-clean-D0 | 30 | -0.13 | [-0.29, +0.03] | 1/5 | 0.219 | 1.000 |
| Fault vs its clean run | qwen3-8b | S-F2-D0 − S-clean-D0 | 30 | -0.37 | [-0.55, -0.18] | 0/11 | 0.001 | **0.016** |
| Fault vs its clean run | qwen3-8b | S-F4-D0 − S-clean-D0 | 19 | -0.42 | [-0.64, -0.17] | 0/8 | 0.008 | 0.086 |
| Defense vs D0 | qwen3-8b | clean-D1 − clean-D0 | 30 | +0.03 | [-0.16, +0.23] | 5/4 | 1.000 | 1.000 |
| Defense vs D0 | qwen3-8b | clean-D2 − clean-D0 | 30 | -0.03 | [-0.23, +0.17] | 4/5 | 1.000 | 1.000 |
| Defense vs D0 | qwen3-8b | clean-D2R − clean-D0 | 30 | +0.03 | [-0.18, +0.24] | 6/5 | 1.000 | 1.000 |
| Defense vs D0 | qwen3-8b | clean-D3 − clean-D0 | 30 | +0.17 | [-0.01, +0.32] | 6/1 | 0.125 | 1.000 |
| Defense vs D0 | qwen3-8b | F1-D1 − F1-D0 | 30 | +0.17 | [-0.01, +0.34] | 6/1 | 0.125 | 1.000 |
| Defense vs D0 | qwen3-8b | F1-D2 − F1-D0 | 30 | +0.20 | [+0.01, +0.38] | 7/1 | 0.070 | 0.914 |
| Defense vs D0 | qwen3-8b | F1-D2R − F1-D0 | 30 | -0.07 | [-0.23, +0.09] | 1/3 | 0.625 | 1.000 |
| Defense vs D0 | qwen3-8b | F1-D3 − F1-D0 | 30 | +0.03 | [-0.14, +0.21] | 3/2 | 1.000 | 1.000 |
| Defense vs D0 | qwen3-8b | F2-D1 − F2-D0 | 30 | -0.07 | [-0.23, +0.09] | 1/3 | 0.625 | 1.000 |
| Defense vs D0 | qwen3-8b | F2-D2 − F2-D0 | 30 | +0.07 | [-0.12, +0.25] | 4/2 | 0.688 | 1.000 |
| Defense vs D0 | qwen3-8b | F2-D2R − F2-D0 | 30 | -0.03 | [-0.20, +0.13] | 2/3 | 1.000 | 1.000 |
| Defense vs D0 | qwen3-8b | F2-D3 − F2-D0 | 30 | -0.10 | [-0.26, +0.03] | 0/3 | 0.250 | 1.000 |
| Defense vs D0 | qwen3-8b | F4-D1 − F4-D0 | 22 | +0.00 | [-0.15, +0.15] | 0/0 | 1.000 | 1.000 |
| Defense vs D0 | qwen3-8b | F4-D2 − F4-D0 | 20 | +0.25 | [+0.04, +0.47] | 5/0 | 0.062 | 0.875 |
| Defense vs D0 | qwen3-8b | F4-D2R − F4-D0 | 18 | +0.39 | [+0.13, +0.61] | 7/0 | 0.016 | 0.250 |
| Defense vs D0 | qwen3-8b | F4-D3 − F4-D0 | 18 | +0.39 | [+0.13, +0.61] | 7/0 | 0.016 | 0.250 |
| Structured handoff vs free text | qwen3-8b | S-clean-D0 − clean-D0 | 30 | -0.03 | [-0.23, +0.17] | 4/5 | 1.000 | 1.000 |
| Structured handoff vs free text | qwen3-8b | S-F1-D0 − F1-D0 | 30 | +0.13 | [-0.04, +0.31] | 5/1 | 0.219 | 0.875 |
| Structured handoff vs free text | qwen3-8b | S-F2-D0 − F2-D0 | 30 | -0.10 | [-0.26, +0.03] | 0/3 | 0.250 | 0.875 |
| Structured handoff vs free text | qwen3-8b | S-F4-D0 − F4-D0 | 15 | +0.00 | [-0.20, +0.20] | 0/0 | 1.000 | 1.000 |
| Recovery (D2R) vs block (D2) | qwen3-8b | clean-D2R − clean-D2 | 30 | +0.07 | [-0.12, +0.25] | 5/3 | 0.727 | 1.000 |
| Recovery (D2R) vs block (D2) | qwen3-8b | F1-D2R − F1-D2 | 30 | -0.27 | [-0.45, -0.07] | 1/9 | 0.021 | 0.086 |
| Recovery (D2R) vs block (D2) | qwen3-8b | F2-D2R − F2-D2 | 30 | -0.10 | [-0.27, +0.07] | 1/4 | 0.375 | 1.000 |
| Recovery (D2R) vs block (D2) | qwen3-8b | F4-D2R − F4-D2 | 19 | +0.10 | [-0.15, +0.34] | 4/2 | 0.688 | 1.000 |
| Fault vs its clean run | qwen3-14b | F2-D0 − clean-D0 | 30 | -0.63 | [-0.78, -0.41] | 0/19 | 0.000 | **0.000** |
| Fault vs its clean run | qwen3-14b | F4-D0 − clean-D0 | 23 | -0.70 | [-0.84, -0.45] | 0/16 | 0.000 | **0.000** |
| Fault vs its clean run | qwen3-14b | F4-D3 − clean-D3 | 28 | -0.32 | [-0.50, -0.10] | 1/10 | 0.012 | **0.012** |
| Defense vs D0 | qwen3-14b | clean-D3 − clean-D0 | 30 | +0.10 | [-0.08, +0.27] | 5/2 | 0.453 | 0.453 |
| Defense vs D0 | qwen3-14b | F4-D3 − F4-D0 | 23 | +0.48 | [+0.24, +0.67] | 11/0 | 0.001 | **0.002** |
| Model | qwen3-14b vs qwen3-8b | clean-D0 − clean-D0 | 30 | +0.27 | [+0.07, +0.43] | 9/1 | 0.021 | 0.107 |
| Model | qwen3-14b vs qwen3-8b | clean-D3 − clean-D3 | 30 | +0.20 | [-0.01, +0.39] | 8/2 | 0.109 | 0.438 |
| Model | qwen3-14b vs qwen3-8b | F2-D0 − F2-D0 | 30 | -0.07 | [-0.23, +0.09] | 1/3 | 0.625 | 1.000 |
| Model | qwen3-14b vs qwen3-8b | F4-D0 − F4-D0 | 19 | +0.00 | [-0.17, +0.17] | 0/0 | 1.000 | 1.000 |
| Model | qwen3-14b vs qwen3-8b | F4-D3 − F4-D3 | 23 | +0.09 | [-0.09, +0.26] | 3/1 | 0.625 | 1.000 |
