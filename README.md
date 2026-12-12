# Hotel reviews sentiment, with a BERT audit of the classifier's errors

Text mining on two Spanish corpora, then fastText sentiment classifiers whose mistakes are reviewed with a pretrained transformer (BETO) from the Hugging Face Hub.

**Key result:** 95.8% accuracy and κ 0.850 separating negative from positive reviews (fastText, held-out test set).

![Co-occurrence network of the Prado tweets](figures/cooccurrence-network.png)

## Data

| Corpus | Size | Content |
| --- | --- | --- |
| Prado Museum tweets | 1,158 tweets; 816 from July 2021 – June 2022 analysed | Timestamp and text |
| Accommodation reviews, Andalusia | 13,241 reviews | Title, review text, rating 1–5 |

Neither dataset is mine to redistribute, so they are not included here. See [`data/README.md`](data/README.md) for their structure.

## What I did

**1. Text mining on the Prado tweets**
- Cleaning: mentions, hashtags, URLs, e-mails and stray symbols removed.
- Linguistic annotation with `udpipe` (lemmas, part of speech), plus manual fixes for times, year ranges and mis-tagged words.
- Keywords with four methods: RAKE, PMI collocations, noun-phrase patterns and TextRank.
- Co-occurrence and correlation networks to identify the period's painters and exhibitions (Carracci, Murillo, Leonardo, *Tornaviaje*…).
- GloVe word embeddings on nouns, adjectives and proper nouns, with nearest neighbours and a t-SNE map.

![GloVe embeddings projected with t-SNE](figures/glove-tsne.png)

**2. Sentiment classification on the reviews** (fastText via `fastrtext`, stratified 80/20 split)

| Target | Classes | Test accuracy | Test κ |
| --- | --- | --- | --- |
| Star rating | 5 | 0.622 | 0.437 |
| Sentiment | 3 (negative, neutral, positive) | 0.829 | 0.615 |
| Sentiment | 2 (negative, positive) | 0.958 | 0.850 |

The five-level model confuses neighbouring ratings; grouping them into sentiment helps, and neutral reviews stay the hardest class (sensitivity 0.38). Most binary errors are negative reviews predicted as positive, the majority class.

![Confusion matrix of the binary model](figures/confusion-binary.png)

**3. Error audit with BETO**

The 97 test reviews the binary model got wrong (out of 2,301) are run through [`finiteautomata/beto-sentiment-analysis`](https://huggingface.co/finiteautomata/beto-sentiment-analysis) (a Spanish BERT fine-tuned on TASS 2020), loaded from the Hugging Face Hub with `transformers` from R via `reticulate`. BETO reads the original review text, with punctuation and stop words, rather than the cleaned tokens fastText uses. BETO classifies 53 of them correctly (55%), calls 15 neutral and gets 29 wrong. Many of the cases it also gets wrong mix praise and complaints, or carry a star rating that does not match the tone of the text.

![BETO verdicts on the fastText errors](figures/beto-audit.png)

## Stack

R · udpipe · textrank · text2vec (GloVe) · fastrtext · Rtsne · igraph / ggraph · caret · yardstick · reticulate · Hugging Face transformers · PyTorch

## Reproduce

```r
# place data/evaluacion.RData first; the udpipe model downloads itself to models/
rmarkdown::render("analysis/text-mining-sentiment.Rmd", output_format = "github_document")
```

The BETO section creates its own Python environment with `transformers` and `torch` via `reticulate::py_require()` (reticulate ≥ 1.41), and the model weights download from the Hugging Face Hub on first use.

## Limitations and next steps

- fastText ignores word order; the next step is fine-tuning a Spanish BERT end to end on these reviews and comparing it with the fastText baseline.
- Classes are imbalanced (6,217 five-star vs 778 two-star reviews); class weights or resampling would help the middle ratings.

## Repository layout

```
analysis/   R Markdown source and rendered report (.md)
figures/    plots used above
data/       data description only
```

---
Project completed in 2024 · More work at [github.com/patriciabordoli](https://github.com/patriciabordoli)
