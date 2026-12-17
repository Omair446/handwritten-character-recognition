# Error analysis: the 20 worst test predictions

Ranked by cross-entropy loss, the negative log of the probability the model gave the true label.

- Test images: 18,800. Mistakes: 1,876 (9.98%).
- Mistakes between look-alike characters (0/O, 1/I/L, 2/Z, 5/S, 9/g/q, F/f, 6/b, U/V, C/L): 1,344 (71.6% of all mistakes).
- Mistakes where the true label was the second guess: 1,431 (76.3%).
- Average confidence when right: 89.1%. When wrong: 59.1%.

![Worst predictions](worst_predictions.png)

| # | Test index | True | Predicted | Confidence | P(true) | True label rank | Loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 12900 | F | d | 98.8% | 0.02% | 17 | 8.61 |
| 2 | 18614 | O | I | 84.7% | 0.02% | 39 | 8.47 |
| 3 | 14024 | n | a | 97.7% | 0.03% | 32 | 8.18 |
| 4 | 13086 | B | e | 98.6% | 0.03% | 15 | 7.98 |
| 5 | 4086 | D | M | 98.1% | 0.03% | 25 | 7.97 |
| 6 | 5889 | C | d | 98.2% | 0.04% | 19 | 7.91 |
| 7 | 120 | 0 | G | 81.7% | 0.04% | 35 | 7.90 |
| 8 | 14313 | S | 1 | 49.1% | 0.04% | 47 | 7.86 |
| 9 | 15646 | d | N | 96.4% | 0.04% | 17 | 7.77 |
| 10 | 9796 | C | e | 98.7% | 0.04% | 9 | 7.72 |
| 11 | 7474 | g | n | 98.0% | 0.05% | 17 | 7.68 |
| 12 | 519 | h | T | 95.1% | 0.05% | 40 | 7.66 |
| 13 | 5136 | d | D | 97.2% | 0.07% | 11 | 7.25 |
| 14 | 9887 | O | r | 95.3% | 0.08% | 19 | 7.16 |
| 15 | 14822 | e | h | 96.6% | 0.08% | 11 | 7.11 |
| 16 | 5166 | d | D | 96.9% | 0.09% | 4 | 7.04 |
| 17 | 15723 | N | V | 97.2% | 0.09% | 6 | 7.01 |
| 18 | 17577 | C | e | 96.6% | 0.09% | 14 | 7.00 |
| 19 | 284 | L | f | 50.2% | 0.10% | 28 | 6.94 |
| 20 | 17868 | n | U | 74.7% | 0.10% | 39 | 6.94 |
