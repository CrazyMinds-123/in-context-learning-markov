# In-context learning on Markov chains, and a stable softmax gradient

Two experiments from a CS771 (Introduction to Machine Learning, IIT Kanpur) team project.

1. **Does a small transformer do Bayesian inference in context?** We compare it with the exact answer, which is known here.
2. **When does the softmax cross-entropy gradient go wrong in floating point?** We derive a version that stays accurate.

## 1. In-context learning as posterior inference

Each sequence comes from one of 4 hidden Markov chains over 8 tokens. The transformer (2 layers, about 105K parameters) only learns to predict the next token and never sees which chain was used. Because the process is known, the best possible predictor can be computed exactly.

| Predictor | Cross-entropy (nats) | Perplexity |
|---|---|---|
| Oracle, knows the chain | 1.347 | 3.85 |
| Bayes, true transition matrices | 1.369 | 3.93 |
| EM mixture, learned from unlabelled text (227 parameters) | 1.369 | 3.93 |
| **Transformer** | **1.385** | **3.99** |
| Bigram, no latent variable | 1.818 | 6.16 |

![Cross-entropy by position](figures/five_predictors.png)

**What we found**

- The transformer stays close to Bayes at every position: mean KL of 0.015 nats, against 0.45 for the bigram model. The gap is largest around the fifth token.
- A linear probe recovers the posterior from the hidden state with held-out R² = 0.81. Random weights give 0.25, and input embeddings alone give 0.07. This shows that the information is present, not that the model uses it.
- **Training diversity matters.** On a chain it has never seen, the transformer trained on 4 chains does worse than a uniform guess (3.50 against 2.08). One trained on a fresh chain per sequence reaches 1.55, almost the same as a Bayesian counting predictor (1.54). In exchange, it does worse on the original 4 chains (1.76 against 1.39).

![Results on an unseen chain and on the original chains](figures/unseen_chain.png)

## 2. A softmax gradient without cancellation

For the correct class, the gradient is `p_y - 1`. When the model is confident, `p_y` rounds to 1 and the gradient becomes exactly 0, with no warning. Rewriting it as minus the sum of the other probabilities avoids the subtraction.

With logits `(m, 0, 0, 0, 0)` and class 0 correct:

| | PyTorch gradient becomes 0 at | Worst relative error of our version |
|---|---|---|
| float32 | m = 16.75 | 2.9e-6 (m up to 80) |
| float64 | m = 36.75 | 3.8e-15 (m up to 150) |

The reference values were computed with 60-digit `mpmath` arithmetic.

![Gradient size and residual](figures/gradient_collapse.png)

## Running it

```bash
pip install torch numpy scikit-learn matplotlib mpmath jupyter
jupyter notebook
```

- `problem1.ipynb`: floating point and the stable gradient
- `problem2.ipynb`: Markov chains, EM, the transformer and the probe

Everything runs on a CPU. Each transformer took about 5 minutes to train.

## Limitations

- This is a toy setting: 8 tokens, 4 chains and one small model. It doesn't show that large language models work the same way.
- The results come from one training run per transformer.

## Credits

This was a team project. The course provided the data generator, the transformer and its training loop. We wrote the posterior, Bayes predictor, EM, probe, counting predictor and stable gradient. AI assistants were used for debugging, explanations and a final review, as declared in the notebooks.
