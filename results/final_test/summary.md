# Final test-set results (161 test images)

| Model | Epochs | Val captcha acc | Test char acc | Test captcha acc | Test captchas wrong (of 161) | Gap (real train - test, char) |
|---|---|---|---|---|---|---|
| Baseline, real only | 50 | 0.221 ± 0.107 | 0.704 ± 0.074 | **0.209 ± 0.107** | 126, 107, 149 | 0.294 |
| Baseline + BN + dropout 0.5, + 5,000 gen | 50 | 0.898 ± 0.011 | 0.972 ± 0.001 | **0.917 ± 0.008** | 13, 12, 15 | 0.028 |
| CNN-CTC, real only | 150 | 0.904 ± 0.011 | 0.957 ± 0.017 | **0.934 ± 0.008** | 9, 12, 11 | 0.043 |
| CNN-CTC + 5,000 gen (final) | 150 | 1.000 ± 0.000 | 0.993 ± 0.006 | **0.990 ± 0.011** | 4, 0, 1 | 0.007 |
