# Dispersión entre prompts de las métricas por prompt

Fuente: `results/today/pythia-70m-centrado/metrics_per_prompt.csv`. `se` = `std / sqrt(num_prompts)`.

| layer | num_prompts | prompt_entropy_mean | prompt_entropy_std | prompt_entropy_se | effective_rank_mean | effective_rank_std | effective_rank_se | effective_rank_centered_mean | effective_rank_centered_std | effective_rank_centered_se | curvature_mean | curvature_std | curvature_se |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 512 | 0.8364 | 0.03106 | 0.001373 | 71.11 | 13.19 | 0.5831 | 70.75 | 13.3 | 0.5876 | 2.102 | 0.01574 | 0.0006958 |
| 1 | 512 | 0.8175 | 0.03031 | 0.001339 | 77.32 | 14.51 | 0.6411 | 84.17 | 15.77 | 0.6971 | 2.063 | 0.02206 | 0.0009749 |
| 2 | 512 | 0.8368 | 0.02446 | 0.001081 | 80.25 | 15.52 | 0.6859 | 87.59 | 16.98 | 0.7506 | 2.019 | 0.02024 | 0.0008946 |
| 3 | 512 | 0.8189 | 0.0272 | 0.001202 | 64.22 | 16.88 | 0.7461 | 68.35 | 18.59 | 0.8214 | 1.958 | 0.02154 | 0.0009518 |
| 4 | 512 | 0.7994 | 0.02752 | 0.001216 | 61.84 | 16.21 | 0.7164 | 67.4 | 18.46 | 0.8158 | 1.987 | 0.02534 | 0.00112 |
| 5 | 512 | 0.8092 | 0.02584 | 0.001142 | 71.77 | 15.35 | 0.6785 | 80.85 | 17.81 | 0.787 | 1.997 | 0.02407 | 0.001064 |
| 6 | 512 | 0.6583 | 0.04131 | 0.001826 | 28.55 | 5.922 | 0.2617 | 78.24 | 15.83 | 0.6994 | 1.954 | 0.04311 | 0.001905 |
