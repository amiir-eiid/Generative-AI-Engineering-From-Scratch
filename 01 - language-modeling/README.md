# From counts to a neural bigram model

Open [Bigram Text Generator](Bigram-Text-Generator.ipynb) and run the cells in order. Install the notebook dependencies with `python -m pip install jupyter numpy pandas matplotlib torch`.

1. Extract overlapping n-grams and count the continuations of each context. For `a b a c`, the observed continuations of `a` are equally likely.
2. Add sentence boundaries, map tokens to integer IDs and store transition counts in matrix C. Each row represents the current token.
3. Normalize each row. Additive smoothing gives the transition from i to j probability `(C[i,j] + alpha) / (row_sum + alpha * vocabulary_size)`. Unseen pairs now have positive probability when alpha is positive.
4. Build training pairs by shifting the sequence one token. The neural model learns a row of logits per input token. Softmax turns that row into next-token probabilities.
5. Generate text by feeding each selected token back into the model. Try changing temperature with a fixed prompt and compare repeated sequences.

Both models see only the current token. Two different sentences ending in the same token therefore give the same next-token distribution within a given bigram model.

[Repository overview](../)
