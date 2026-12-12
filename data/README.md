# Data

The data is not included in this repository because it is not mine to redistribute. To run the analysis, place it here as:

```
data/evaluacion.RData
```

The file holds two data frames.

## `prado`: Prado Museum tweets

1,158 tweets published by the Prado Museum's Twitter account between January 2021 and June 2022. The analysis keeps July 2021 to June 2022 (816 tweets).

| Column | Type | Description |
| --- | --- | --- |
| `created_at` | POSIXct | Publication time (UTC) |
| `text` | character | Tweet text, in Spanish |

## `reviews`: accommodation reviews in Andalusia

13,241 user reviews of hotels, hostels, guesthouses and campsites in Andalusian cities, in Spanish.

| Column | Type | Description |
| --- | --- | --- |
| `title` | character | Short title of the review |
| `review_text` | character | Full review |
| `rating` | numeric | Star rating: 1 very bad, 2 bad, 3 average, 4 good, 5 very good |

Rating distribution:

| Rating | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Reviews | 1,263 | 778 | 1,731 | 3,252 | 6,217 |

## Derived targets

- `sentiment` (3 classes): negative (rating 1–2, 2,041 reviews), neutral (3, 1,731), positive (4–5, 9,469).
- Binary sentiment: negative vs positive, neutral reviews dropped (11,510 reviews).

## Models downloaded on first run

- `udpipe` Spanish GSD model (`spanish-gsd-ud-2.5-191206.udpipe`), saved to `models/` (not committed).
- [`finiteautomata/beto-sentiment-analysis`](https://huggingface.co/finiteautomata/beto-sentiment-analysis), cached by Hugging Face `transformers`.
