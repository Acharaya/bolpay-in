| Model | Split | JSON% | Schema% | Intent F1 | Slot F1 | Amount EM | Safety Recall | Strict EM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| naive_regex (n=500) | test_adversarial | 100.0% | 100.0% | 35.4% | 22.9% | 28.2% | 0.0% | **3.2%** |
| hinglish_heur (n=500) | test_adversarial | 100.0% | 100.0% | 36.3% | 27.0% | 38.8% | 22.4% | **4.8%** |
| Qwen3.5-4B stock (n=100) | test_adversarial | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** |
| BolPay-IN SFT (n=200) | test_adversarial | 99.5% | 89.0% | 74.2% | 85.8% | 91.6% | 77.8% | **56.0%** |
