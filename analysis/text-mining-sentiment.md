Museum Tweets and Hotel Reviews: Text Mining, fastText Sentiment and a
BETO Error Audit
================
Patricia Bordonaba
2024-09-08

- [0. Libraries and data](#0-libraries-and-data)
- [1. Text mining of the Prado
  tweets](#1-text-mining-of-the-prado-tweets)
  - [1.1 Cleaning](#11-cleaning)
  - [1.2 Linguistic annotation](#12-linguistic-annotation)
  - [1.3 Most frequent terms](#13-most-frequent-terms)
  - [1.4 Keywords](#14-keywords)
  - [1.5 Co-occurrences](#15-co-occurrences)
  - [1.6 Correlations](#16-correlations)
  - [1.7 Painters and exhibitions](#17-painters-and-exhibitions)
  - [1.8 Word embeddings (GloVe)](#18-word-embeddings-glove)
- [2. Sentiment classification of accommodation
  reviews](#2-sentiment-classification-of-accommodation-reviews)
  - [2.1 Five-level rating](#21-five-level-rating)
  - [2.2 Three-class sentiment](#22-three-class-sentiment)
  - [2.3 Binary sentiment (negative vs
    positive)](#23-binary-sentiment-negative-vs-positive)
  - [2.4 Summary](#24-summary)
- [3. Auditing the binary classifier’s errors with
  BETO](#3-auditing-the-binary-classifiers-errors-with-beto)
- [4. Figures for the README](#4-figures-for-the-readme)
- [5. Session info](#5-session-info)

Two Spanish corpora. Part 1 mines 1,158 tweets from the Prado Museum
account: linguistic annotation, keyword extraction, co-occurrence
networks and word embeddings. Part 2 trains fastText sentiment
classifiers on 13,241 accommodation reviews from Andalusia, and Part 3
audits the binary classifier’s errors with a Spanish BERT model (BETO)
from the Hugging Face Hub.

**Data:** neither dataset is redistributable, so they are not in the
repository. Place them as `data/evaluacion.RData` (two data frames,
`prado` and `reviews`; see `data/README.md`).

**How to run:** the `udpipe` model is downloaded to `models/` on the
first run. Part 3 sets up its own Python environment with `transformers`
and `torch` through `reticulate` (version 1.41 or later). Interactive
widgets (data tables, network and t-SNE explorers) only appear in the
HTML version of the report.

# 0. Libraries and data

``` r
rm(list = ls())
suppressPackageStartupMessages({
  library(here)
  library(dplyr)
  library(tidyverse)
  library(knitr)
  library(ggplot2)
  library(lattice)
  library(udpipe)
  library(textrank)
  library(igraph)
  library(ggraph)
  library(text2vec)
  library(Rtsne)
  library(ggrepel)
  library(ggiraph)
  library(visNetwork)
  library(DT)
  library(fastrtext)
  library(yardstick)
  library(reticulate)
})

dir.create(here("models"), showWarnings = FALSE)

# Interactive widgets only render in HTML output
is_html <- knitr::pandoc_to(c("html", "html4", "html5"))

show_table <- function(x, n = NULL, caption = NULL) {
  if (!is.null(n)) x <- head(x, n)
  knitr::kable(x, caption = caption, digits = 3)
}

plot_network <- function(edges, title, subtitle = "Nouns, adjectives and proper nouns", weight = "cooc") {
  g <- graph_from_data_frame(edges)
  ggraph(g, layout = "fr") +
    geom_edge_link(aes(width = .data[[weight]], edge_alpha = .data[[weight]]), edge_colour = "lightgreen") +
    geom_node_text(aes(label = name), col = "darkblue", size = 3) +
    theme_graph(base_family = "sans") +
    theme(legend.position = "none", plot.title = element_text(size = 14), plot.margin = margin(0, 0, 0, 0)) +
    labs(title = title, subtitle = subtitle)
}

interactive_network <- function(edges, n = 130) {
  edges <- head(edges, n)
  colnames(edges)[3] <- "width"
  edges$width <- scales::rescale(edges$width, to = c(0, 30))
  visIgraph(graph_from_data_frame(edges)) %>%
    visEdges(color = list(color = "gray", highlight = "lightgreen"), arrows = list(to = list(enabled = FALSE))) %>%
    visNodes(size = 15, font = list(size = 22))
}

freq_barchart <- function(df, value, title, xlab, n = 25) {
  barchart(reformulate(value, "key"), data = head(df, n), col = "lightgreen",
           main = list(title, cex = 1), xlab = xlab)
}
```

``` r
load(here("data", "evaluacion.RData"))
```

# 1. Text mining of the Prado tweets

The `prado` data frame has 1,158 tweets from the Prado Museum account
with two columns: `created_at` (timestamp, January 2021 to June 2022)
and `text`.

## 1.1 Cleaning

A new column, `textmining`, holds the cleaned text.

``` r
clean_tweet <- function(text) {
  text %>%
    gsub("@\\w+", "", .) %>%                                     # mentions
    gsub("#\\w+", "", .) %>%                                     # hashtags
    gsub("http[^[:blank:]]*", "", .) %>%                         # URLs
    gsub("\\w+@\\w+.\\w+", "", .) %>%                            # e-mails
    gsub("([.]|,|;|:)([[:alpha:]])", "\\1 \\2", .) %>%           # space after punctuation
    gsub("[^[:alpha:][:digit:][:space:].,:;-]", "", .) %>%       # keep letters, digits, basic punctuation
    gsub("\\s{2,}", " ", .) %>%
    trimws()
}
prado$textmining <- clean_tweet(prado$text)
```

The analysis covers July 2021 to June 2022.

``` r
prado$created_at <- as.POSIXct(prado$created_at, format = "%Y-%m-%d %H:%M:%S")
prado_filtered <- prado %>%
  filter(created_at >= as.POSIXct("2021-07-01") & created_at < as.POSIXct("2022-07-01"))
nrow(prado_filtered)
```

    ## [1] 816

``` r
show_table(prado_filtered[, c("created_at", "textmining")], n = 5)
```

| created_at | textmining |
|:---|:---|
| 2022-06-30 12:19:06 | La noche del 29 de junio el Museo del Prado acogió un encuentro de los líderes mundiales en la cumbre de la OTAN. Pero antes la cultura fue la protagonista |
| 2022-06-30 09:54:31 | Ayer, gracias a la gran cobertura mediática de la cumbre de la OTAN, millones de personas pudieron admirar la riqueza de nuestro patrimonio cultural. Hoy, el Prado vuelve a abrir con normalidad. Os esperamos |
| 2022-06-29 11:36:00 | : La Virgen de la granada y Funeral de San Antonio abad, de , con comentarios de Miguel Falomir, director del Museo del Prado |
| 2022-06-29 10:32:00 | Las hilanderas, de Velázquez, con comentarios de Javier Portús, Jefe de Conservación de Pintura Española del Museo del Prado |
| 2022-06-29 08:13:53 | Descubriendo huellas dactilares en la obra de Baldung Grien |

## 1.2 Linguistic annotation

Tokenisation, part-of-speech tagging and lemmatisation with `udpipe` and
the Spanish GSD model.

``` r
udpipe_file <- here("models", "spanish-gsd-ud-2.5-191206.udpipe")
if (!file.exists(udpipe_file)) {
  udpipe_download_model(language = "spanish-gsd", model_dir = here("models"))
}
ud_model <- udpipe_load_model(file = udpipe_file)

x <- udpipe(x = prado_filtered$textmining, ud_model, parallel.cores = 1, parser = "none")
x <- as.data.frame(x)
x$lemma <- tolower(x$lemma)

x %>% count(upos, sort = TRUE) %>% show_table()
```

| upos  |    n |
|:------|-----:|
| ADP   | 5294 |
| NOUN  | 4457 |
| DET   | 4346 |
| PROPN | 4034 |
| PUNCT | 1813 |
| VERB  | 1377 |
| NA    | 1177 |
| ADJ   |  926 |
| NUM   |  724 |
| CCONJ |  612 |
| PRON  |  347 |
| ADV   |  325 |
| AUX   |  271 |
| SCONJ |  128 |
| X     |   86 |
| SYM   |   29 |

Tokens the model cannot tag are labelled `X`:

``` r
x %>% filter(upos == "X") %>% count(lemma, sort = TRUE) %>% show_table(n = 20)
```

| lemma     |   n |
|:----------|----:|
| 12.30h    |   9 |
| 10.30h    |   7 |
| 17.00h    |   7 |
| 100-102   |   5 |
| b         |   5 |
| c         |   4 |
| online    |   4 |
| 1838-1874 |   3 |
| 79b       |   3 |
| n1        |   3 |
| 17.30h    |   2 |
| 18.15h    |   2 |
| 55b       |   2 |
| 5g        |   2 |
| 9.50am    |   2 |
| am        |   2 |
| conoz     |   2 |
| etc.      |   2 |
| z         |   2 |
| 1541-1544 |   1 |

Times (`12.30h`, `9.50am`) and year ranges (`1541-1544`) are not tagged
as numbers, and a few words get no lemma. The corrections below fix
them.

``` r
manual <- tibble::tribble(
  ~token,      ~upos,  ~lemma,
  "online",    "ADJ",  "online",
  "conoz",     "VERB", "conocer",
  "reconoz",   "VERB", "reconocer",
  "sala",      "NOUN", "sala",
  "gigapixel", "NOUN", "gigapixel",
  "co2",       "NOUN", "co2"
)
for (i in seq_len(nrow(manual))) {
  hit <- tolower(x$token) == manual$token[i]
  x$upos[hit]  <- manual$upos[i]
  x$lemma[hit] <- manual$lemma[i]
}

is_time  <- grepl("[[:digit:]]h", x$lemma) | grepl("[[:digit:]](am|pm)", x$lemma)
is_range <- grepl("\\d{3}-\\d{3}", x$lemma) | grepl("\\d{4}/\\d{4}", x$lemma)
x$upos[is_time | is_range] <- "NUM"

x %>% filter(is_time | is_range) %>% distinct(token, lemma, upos) %>% show_table(n = 10)
```

| token     | lemma     | upos |
|:----------|:----------|:-----|
| 100-102   | 100-102   | NUM  |
| 2021-2022 | 2021-2022 | NUM  |
| 11h       | 11h       | NUM  |
| 17h       | 17h       | NUM  |
| 18.30h    | 18.30h    | NUM  |
| 1848-1921 | 1848-1921 | NUM  |
| 16:30h    | 16:30h    | NUM  |
| 9.50h     | 9.50h     | NUM  |
| 1541-1544 | 1541-1544 | NUM  |
| 16.30h    | 16.30h    | NUM  |

``` r
# Browse nouns, verbs, adjectives and proper nouns to spot tagging errors (HTML only)
x %>% filter(upos %in% c("NOUN", "VERB", "ADJ", "PROPN")) %>% select(token, lemma, upos) %>% DT::datatable()
```

Reviewing those terms surfaced wrong lemmas and tags, corrected here.
Matching is case-insensitive on the token (or on the lemma, where
stated).

``` r
lemma_fixes_by_token <- list(
  "aprender" = c("aprende"),
  "descubrir" = c("descubriendo"),
  "impartir" = c("impartida"),
  "dedicar" = c("dedicadas"),
  "animar" = c("anímate", "animéis"),
  "arrodillar" = c("arrodillado"),
  "asomar" = c("asoma"),
  "atribuir" = c("atribuidas", "atribuidos"),
  "atrever" = c("atrévete"),
  "aunar" = c("aúna"),
  "ceder" = c("cedidos"),
  "celebrar" = c("celebrada", "celebrado"),
  "clausurar" = c("clausura"),
  "colgar" = c("colgada"),
  "comentar" = c("comentado", "comentada"),
  "comer" = c("come"),
  "buscar" = c("buscados"),
  "comisariar" = c("comisariado", "comisariada"),
  "componer" = c("compuesto", "compuesta"),
  "concebir" = c("concibió"),
  "conocer" = c("conocida", "conocido"),
  "construir" = c("construido", "construida"),
  "abrir" = c("abiertas", "abierta", "abierto"),
  "abarquillar" = c("abarquillada"),
  "retrato" = c("retratos"),
  "prorrogar" = c("prorroga"),
  "su" = c("suyo"),
  "afín" = c("afines"),
  "anatomía" = c("anatomía"),
  "apasionado" = c("apasionada", "apasionado"),
  "americano" = c("americana"),
  "audioguía" = c("audioguía"),
  "aureliano" = c("aureliano"),
  "basar" = c("basado"),
  "biografía" = c("biografía"),
  "apolo" = c("apolo"),
  "último" = c("últimos", "último"),
  "pintado" = c("pintado", "pintada", "pintados", "pintadas")
)

for (lem in names(lemma_fixes_by_token)) {
  x$lemma[tolower(x$token) %in% lemma_fixes_by_token[[lem]]] <- lem
}
```

``` r
upos_fixes_by_token <- list(
  "NOUN" = c("anatomía", "bienestar", "cita", "altar", "clausura", "audioguía", "biografía", "domingo", "julio", "filosofía", "cine", "itinerario", "museo", "historia", "amigos", "atrapador", "lunes", "jefe", "conservación", "pintura", "junio", "guía", "app", "store", "curso", "agosto", "consultas", "encuentro", "educación", "museos", "convocatoria", "septiembre", "restaurador", "seminario", "exposición", "vídeo", "infanta", "visita", "climatización", "mantenimiento", "técnico", "técnicos", "gestión", "emergencias", "sábados", "tríptico", "octubre", "enero", "catálogo", "arquitectura", "proyecto"),
  "DET" = c("suyo"),
  "ADJ" = c("afines", "apasionada", "apasionado", "americana", "española", "internacional", "nacional", "gótica"),
  "PROPN" = c("alpes", "aureliano", "apolo"),
  "VERB" = c("basado")
)

upos_fixes_by_lemma <- list(
  "ADJ" = c("último", "barroco", "guiado", "dedicado", "pintado", "pintada"),
  "NOUN" = c("museo", "amigo", "facebook", "youtube", "instagram", "febrero", "san", "pintura", "universidad")
)

for (tag in names(upos_fixes_by_token)) {
  x$upos[tolower(x$token) %in% upos_fixes_by_token[[tag]]] <- tag
}
for (tag in names(upos_fixes_by_lemma)) {
  x$upos[x$lemma %in% upos_fixes_by_lemma[[tag]]] <- tag
}
```

## 1.3 Most frequent terms

``` r
top_terms <- function(tag) {
  f <- txt_freq(subset(x, upos == tag)$lemma)
  f$key <- factor(f$key, levels = rev(f$key))
  f
}
nouns   <- top_terms("NOUN")
adjs    <- top_terms("ADJ")
verbs   <- top_terms("VERB")
propns  <- top_terms("PROPN")

freq_barchart(nouns,  "freq", "Most frequent nouns",        "Frequency", n = 20)
```

![](text-mining-sentiment_files/figure-gfm/frequent-terms-1.png)<!-- -->

``` r
freq_barchart(adjs,   "freq", "Most frequent adjectives",   "Frequency", n = 20)
```

![](text-mining-sentiment_files/figure-gfm/frequent-terms-2.png)<!-- -->

``` r
freq_barchart(verbs,  "freq", "Most frequent verbs",        "Frequency")
```

![](text-mining-sentiment_files/figure-gfm/frequent-terms-3.png)<!-- -->

``` r
freq_barchart(propns, "freq", "Most frequent proper nouns", "Frequency")
```

![](text-mining-sentiment_files/figure-gfm/frequent-terms-4.png)<!-- -->

## 1.4 Keywords

Four methods, all on nouns, adjectives and proper nouns, keeping
multi-word keywords that appear more than five times.

**RAKE** (Rapid Automatic Keyword Extraction), up to three-word
keywords:

``` r
relevant <- x$upos %in% c("NOUN", "ADJ", "PROPN")

prado_rake <- keywords_rake(x = x, term = "lemma", group = "doc_id", relevant = relevant, ngram_max = 3)
prado_rake <- subset(prado_rake, freq > 5 & ngram > 1)
prado_rake$key <- factor(prado_rake$keyword, levels = rev(prado_rake$keyword))
freq_barchart(prado_rake, "rake", "Keywords: RAKE", "RAKE score")
```

![](text-mining-sentiment_files/figure-gfm/rake-1.png)<!-- -->

**PMI collocations**: word sequences that co-occur more often than
chance would predict.

``` r
prado_pmi <- keywords_collocation(subset(x, upos %in% c("NOUN", "ADJ", "PROPN")),
                                  term = "lemma", group = "doc_id", n_min = 5)
prado_pmi$key <- factor(prado_pmi$keyword, levels = rev(prado_pmi$keyword))
freq_barchart(prado_pmi, "pmi", "Keywords: PMI collocations", "Pointwise mutual information")
```

![](text-mining-sentiment_files/figure-gfm/pmi-1.png)<!-- -->

**Noun phrases** with the pattern `(A|N)*N(P+D*(A|N)*N)*`. Pronouns and
numbers are excluded so they are not read as nouns or adjectives.
Phrases contained in a longer keyword are dropped.

``` r
x$phrase_tag <- as_phrasemachine(x$upos, type = "upos")
x$phrase_tag[x$upos %in% c("PRON", "NUM")] <- "O"

prado_phrases <- keywords_phrases(x$phrase_tag, term = tolower(x$token),
                                  pattern = "(A|N)*N(P+D*(A|N)*N)*", is_regex = TRUE, detailed = FALSE)
prado_phrases <- subset(prado_phrases, freq > 5 & ngram > 1)

nested_phrases <- c("pródigo de murillo", "hijo pródigo", "copia de mona", "mona lisa", "conservación de pintura",
                    "jefe de conservación", "frescos de la capilla", "capilla herrera", "días de la semana",
                    "san bernardino", "bernardino de siena", "donaciones de la fundación", "rafael lópez",
                    "lópez guzmán", "cuarenta años", "años de amistad", "planteamientos sobre la práctica")
prado_phrases <- subset(prado_phrases, !(keyword %in% nested_phrases))
prado_phrases$key <- factor(prado_phrases$keyword, levels = rev(prado_phrases$keyword))
freq_barchart(prado_phrases, "freq", "Keywords: noun phrases", "Frequency")
```

![](text-mining-sentiment_files/figure-gfm/noun-phrases-1.png)<!-- -->

**TextRank** builds a graph of consecutive relevant words and combines
the strongest into keywords.

``` r
prado_textrank <- textrank_keywords(x$token, relevant = relevant, ngram_max = 4, sep = " ")
prado_textrank <- subset(prado_textrank$keywords, freq > 5 & ngram > 1)
prado_textrank <- subset(prado_textrank, !(keyword %in% c("López Guzmán", "da Vinci")))
prado_textrank$key <- factor(prado_textrank$keyword, levels = rev(prado_textrank$keyword))
freq_barchart(prado_textrank, "freq", "Keywords: TextRank", "Frequency")
```

![](text-mining-sentiment_files/figure-gfm/textrank-1.png)<!-- -->

``` r
wordcloud::wordcloud(words = prado_textrank$keyword, freq = prado_textrank$freq, random.order = FALSE,
                     colors = RColorBrewer::brewer.pal(8, "Dark2"), scale = c(1.7, 0.3))
```

![](text-mining-sentiment_files/figure-gfm/wordcloud-1.png)<!-- -->

## 1.5 Co-occurrences

How often each term is followed by another. Words that are routine in
the museum’s posts (museum, Prado, video, visit…) are removed so the
topics stand out.

``` r
routine_words <- c("último", "día", "semana", "año", "sala", "español", "inglés", "obra", "maestro", "arte", "museo",
                   "prado", "vídeo", "conferencia", "canal", "youtube", "colección", "visita", "guiado", "exposición",
                   "instagram", "facebook", "conservación", "pintura", "comisario", "muestra", "lunes", "domingo",
                   "taquilla")
terms <- subset(x, upos %in% c("ADJ", "NOUN", "PROPN") & !(lemma %in% routine_words))

cooc_next <- cooccurrence(terms$lemma)
show_table(cooc_next, n = 15)
```

| term1          | term2          | cooc |
|:---------------|:---------------|-----:|
| iberoamericano | españa         |   38 |
| mona           | lisa           |   35 |
| hijo           | pródigo        |   34 |
| pródigo        | murillo        |   33 |
| tornaviaje     | iberoamericano |   32 |
| murillo        | barroco        |   30 |
| barroco        | andaluz        |   30 |
| leonardo       | copia          |   27 |
| copia          | mona           |   27 |
| annibale       | carracci       |   26 |
| capilla        | herrera        |   24 |
| fundación      | amigo          |   23 |
| carracci       | fresco         |   22 |
| fresco         | capilla        |   22 |
| javier         | portús         |   17 |

``` r
p_cooc <- plot_network(head(cooc_next, 120), "Co-occurrences (consecutive words)")
p_cooc
```

![](text-mining-sentiment_files/figure-gfm/cooc-next-network-1.png)<!-- -->

Allowing one word in between (skip-gram of 1):

``` r
cooc_skip <- cooccurrence(terms$lemma, skipgram = 1)
plot_network(head(cooc_skip, 120), "Co-occurrences (words within two positions)")
```

![](text-mining-sentiment_files/figure-gfm/cooc-skip-1.png)<!-- -->

``` r
interactive_network(cooc_skip)
```

## 1.6 Correlations

Which terms appear in the same sentence, measured by correlation over a
sentence-term matrix (terms with at least 10 occurrences, \|r\| \> 0.2).

``` r
terms$id <- unique_identifier(terms, fields = c("doc_id", "sentence_id"))
dtm_prado <- document_term_frequencies(terms, document = "id", term = "lemma") %>%
  document_term_matrix() %>%
  dtm_remove_lowfreq(minfreq = 10)

term_cor <- as_cooccurrence(dtm_cor(dtm_prado))
term_cor$cooc <- abs(term_cor$cooc)
term_cor <- subset(term_cor, term1 < term2 & cooc > 0.2)
term_cor <- term_cor[order(term_cor$cooc, decreasing = TRUE), ]
rownames(term_cor) <- NULL

show_table(term_cor, n = 15)
```

| term1       | term2       | cooc |
|:------------|:------------|-----:|
| annibale    | carracci    |    1 |
| lisa        | mona        |    1 |
| afinidad    | castillo    |    1 |
| afinidad    | diferencia  |    1 |
| castillo    | diferencia  |    1 |
| afinidad    | estilístico |    1 |
| castillo    | estilístico |    1 |
| diferencia  | estilístico |    1 |
| afinidad    | narrativo   |    1 |
| castillo    | narrativo   |    1 |
| diferencia  | narrativo   |    1 |
| estilístico | narrativo   |    1 |
| hijo        | pródigo     |    1 |
| bernardino  | siena       |    1 |
| quinta      | sordo       |    1 |

``` r
plot_network(head(term_cor, 120), "Term correlations")
```

![](text-mining-sentiment_files/figure-gfm/correlations-1.png)<!-- -->

## 1.7 Painters and exhibitions

Reading the networks above gives the main painters and exhibitions of
the period:

- **Annibale Carracci**: *The frescoes of the Herrera Chapel*.
- **Goya**: *San Bernardino of Siena*.
- **Leonardo**: *Leonardo and the copy of the Mona Lisa*.
- **Murillo**: *Murillo’s Prodigal Son and the art of storytelling in
  the Andalusian Baroque*.
- **Luis Paret** and **Francisco Pradilla**.
- Other exhibition: *Tornaviaje. Ibero-American art in Spain*.
- Other painters: Clara Peeters, Sofonisba Anguissola, Hieronymus Bosch,
  Velázquez.

Two exhibitions in detail: the first five tweets about each and their
co-occurrences.

``` r
topic_tweets <- function(pattern) {
  prado_filtered %>%
    filter(grepl(pattern, text, ignore.case = TRUE)) %>%
    select(created_at, text) %>%
    arrange(created_at) %>%
    head(5)
}
topic_cooc <- function(pattern) {
  docs <- as.character(which(grepl(pattern, prado_filtered$text, ignore.case = TRUE)))  # udpipe doc_id = row number
  t <- subset(x, doc_id %in% docs & upos %in% c("NOUN", "ADJ", "PROPN"))
  cooccurrence(t$lemma)
}
```

### Tornaviaje

``` r
show_table(topic_tweets("Tornaviaje"))
```

| created_at | text |
|:---|:---|
| 2021-09-10 11:37:00 | Próximas exposiciones en el Museo del Prado: “Donaciones de la Fundación Amigos del Museo del Prado”, “El Hijo pródigo de Murillo y el arte de narrar en el Barroco andaluz”, “Leonardo y la copia de Mona Lisa”, “Tornaviaje. Arte Iberoamericano en España” <https://t.co/hMfTOB2RBS> <https://t.co/njnlIScM7N> |
| 2021-10-04 08:33:38 | Sigue en directo la rueda de prensa de la exposición “Tornaviaje. Arte Iberoamericano en España”. A las 11h en nuestro canal de YouTube <https://t.co/DZsYI6LlKN> \#Tornaviaje <https://t.co/9SlnD01L6P> |
| 2021-10-04 09:08:25 | Sigue en directo la rueda de prensa de la exposición “Tornaviaje. Arte iberoamericano en España”, a través de nuestro canal de YouTube <https://t.co/rbk9RMK3Ff> \#Tornaviaje <https://t.co/cO3qXLvWR1> |
| 2021-10-04 10:36:19 | Hoy se ha presentado la exposición “\#Tornaviaje. Arte iberoamericano en España”, sobre las obras de arte que llegaron desde América a España durante la Edad Moderna. La muestra se podrá visitar hasta el 12 de febrero gracias al patrocinio de @FundacionAxa <https://t.co/kRM1KI7jKk> <https://t.co/l0rdLLKH9t> |
| 2021-10-04 12:29:35 | \#Tornaviaje: El Museo del Prado propone un recorrido por la cultura artística americana llegada a España en la Edad Moderna. Con el patrocinio de @FundacionAXA <https://t.co/2w5D4K8dLu> <https://t.co/MpIDpkLTEn> |

``` r
cooc_tornaviaje <- topic_cooc("Tornaviaje")
show_table(cooc_tornaviaje, n = 15)
```

| term1 | term2 | cooc |
|:------|:------|-----:|

``` r
plot_network(head(cooc_tornaviaje, 100), "Co-occurrences: Tornaviaje")
```

![](text-mining-sentiment_files/figure-gfm/tornaviaje-1.png)<!-- -->

### Murillo’s Prodigal Son

``` r
show_table(topic_tweets("HijoPródigoMurillo|Murillo"))
```

| created_at | text |
|:---|:---|
| 2021-09-10 11:37:00 | Próximas exposiciones en el Museo del Prado: “Donaciones de la Fundación Amigos del Museo del Prado”, “El Hijo pródigo de Murillo y el arte de narrar en el Barroco andaluz”, “Leonardo y la copia de Mona Lisa”, “Tornaviaje. Arte Iberoamericano en España” <https://t.co/hMfTOB2RBS> <https://t.co/njnlIScM7N> |
| 2021-09-20 09:02:39 | En unos minutos comenzará la rueda de prensa de la exposición “El Hijo pródigo de Murillo y el arte de narrar del Barroco andaluz”. Os animamos a seguirla en directo en <https://t.co/ZBcfCB2Kr0> <https://t.co/gGtqDdxU6p> |
| 2021-09-20 10:56:24 | Hoy se ha presentado a los medios de comunicación la exposición “El Hijo pródigo de Murillo y el arte de narrar del Barroco andaluz”. La muestra, que cuenta con la colaboración de la @ComunidadMadrid, se podrá visitar hasta el 23 de enero de 2022 <https://t.co/nl5SNY44c2> <https://t.co/CphZzpOkqd> |
| 2021-09-20 11:25:15 | Hoy a las 18h os animamos a seguir la inauguración de la exposición “El Hijo pródigo de Murillo y el arte de narrar del Barroco andaluz”, en directo, a través de nuestros perfiles de Instagram (@museoprado) y Facebook (@museonacionaldelprado ) <https://t.co/bhMXg3XzGd> |
| 2021-09-21 07:27:00 | Exposición “El Hijo pródigo de Murillo y el arte de narrar en el Barroco andaluz”. Hasta el 23 de enero de 2022 en el Museo del Prado <https://t.co/8QYGKkFDDr> |

``` r
cooc_murillo <- topic_cooc("HijoPródigoMurillo|Murillo")
show_table(cooc_murillo, n = 15)
```

| term1 | term2 | cooc |
|:------|:------|-----:|

``` r
plot_network(head(cooc_murillo, 100), "Co-occurrences: Murillo's Prodigal Son")
```

![](text-mining-sentiment_files/figure-gfm/murillo-1.png)<!-- -->

## 1.8 Word embeddings (GloVe)

One document per tweet, made of its noun, adjective and proper-noun
lemmas.

``` r
lemmas_by_doc <- subset(x, upos %in% c("NOUN", "ADJ", "PROPN"), select = c("doc_id", "lemma"))
lemmas_by_doc <- split(lemmas_by_doc$lemma, lemmas_by_doc$doc_id)
docs <- data.frame(id = names(lemmas_by_doc), text = vapply(lemmas_by_doc, paste, "", collapse = " "))
```

Vocabulary: routine words plus a few uninformative ones are removed, and
terms with fewer than five occurrences are pruned. The term
co-occurrence matrix uses a window of five words.

``` r
glove_stopwords <- c(routine_words, "parte", "mañana", "b", "dar", "semana")

tokens <- space_tokenizer(docs$text)
it <- itoken(tokens, progressbar = FALSE)
vocab <- create_vocabulary(it, stopwords = iconv(glove_stopwords, to = "UTF-8"))
vocab <- prune_vocabulary(vocab, term_count_min = 5)
vectorizer <- vocab_vectorizer(vocab)
tcm <- create_tcm(it, vectorizer, skip_grams_window = 5)
nrow(vocab)
```

    ## [1] 388

The corpus is small, so 50 dimensions with `x_max = 10`, up to 100
iterations with early stopping. Main and context vectors are summed.

``` r
set.seed(123)
glove <- GlobalVectors$new(rank = 50, x_max = 10)
wv_main <- glove$fit_transform(tcm, n_iter = 100, convergence_tol = 0.005, n_threads = 1)
word_vectors <- wv_main + t(glove$components)
```

### Nearest neighbours

``` r
nearest <- function(w, n = 8) {
  cos_sim <- sim2(x = word_vectors, y = word_vectors[w, , drop = FALSE], method = "cosine", norm = "l2")
  sims <- head(sort(cos_sim[, 1], decreasing = TRUE), n)
  data.frame(term = names(sims), cosine = round(sims, 3), row.names = NULL)
}
for (w in c("murillo", "bernardino", "brueghel", "capilla")) {
  print(show_table(nearest(w), caption = paste("Nearest terms to", w)))
}
```

    ## 
    ## 
    ## Table: Nearest terms to murillo
    ## 
    ## |term       | cosine|
    ## |:----------|------:|
    ## |murillo    |  1.000|
    ## |pródigo    |  0.748|
    ## |barroco    |  0.689|
    ## |andaluz    |  0.575|
    ## |hijo       |  0.546|
    ## |serie      |  0.465|
    ## |neologismo |  0.383|
    ## |pintado    |  0.381|
    ## 
    ## 
    ## Table: Nearest terms to bernardino
    ## 
    ## |term       | cosine|
    ## |:----------|------:|
    ## |bernardino |  1.000|
    ## |siena      |  0.676|
    ## |san        |  0.445|
    ## |boceto     |  0.391|
    ## |goya       |  0.372|
    ## |sofonisba  |  0.370|
    ## |murillo    |  0.343|
    ## |pérez      |  0.327|
    ## 
    ## 
    ## Table: Nearest terms to brueghel
    ## 
    ## |term       | cosine|
    ## |:----------|------:|
    ## |brueghel   |  1.000|
    ## |viejo      |  0.634|
    ## |jan        |  0.555|
    ## |rubens     |  0.534|
    ## |olfato     |  0.489|
    ## |diversidad |  0.414|
    ## |gratuito   |  0.395|
    ## |marzo      |  0.380|
    ## 
    ## 
    ## Table: Nearest terms to capilla
    ## 
    ## |term     | cosine|
    ## |:--------|------:|
    ## |capilla  |  1.000|
    ## |herrera  |  0.675|
    ## |fresco   |  0.660|
    ## |carracci |  0.615|
    ## |lugar    |  0.508|
    ## |junio    |  0.498|
    ## |annibale |  0.476|
    ## |estudios |  0.417|

### t-SNE projection

Perplexity 20 (values between 5 and 50 were tried; 20 kept clusters of
related artists and exhibitions together).

``` r
set.seed(123)
tsne <- Rtsne(word_vectors, dims = 2, perplexity = 20, max_iter = 2000)
tsne_df <- data.frame(x = tsne$Y[, 1], y = tsne$Y[, 2], term = rownames(word_vectors))[1:250, ]

p_tsne <- ggplot(tsne_df, aes(x, y)) +
  geom_point(size = 0.8) +
  geom_text_repel(aes(label = term), size = 2.8, box.padding = 0.1, color = "darkblue", max.overlaps = 20) +
  labs(title = "Prado tweets: GloVe embeddings projected with t-SNE", x = NULL, y = NULL) +
  theme_bw()
p_tsne
```

![](text-mining-sentiment_files/figure-gfm/tsne-1.png)<!-- -->

``` r
ggobj <- ggplot(tsne_df, aes(x, y, tooltip = term, data_id = term)) +
  geom_point_interactive() +
  geom_text_repel(aes(label = term), size = 2.8, box.padding = 0.1, color = "darkblue") +
  labs(title = "Prado tweets: GloVe embeddings (t-SNE)", x = NULL, y = NULL) + theme_bw()
girafe(ggobj = ggobj, width_svg = 9.6, height_svg = 8) %>% girafe_options(opts_zoom(min = 1, max = 3))
```

# 2. Sentiment classification of accommodation reviews

The `reviews` data frame has 13,241 reviews of hotels, hostels and
campsites in Andalusia: `title`, `review_text` and `rating` (1 = very
bad to 5 = very good).

``` r
reviews <- reviews %>%
  mutate(rating = factor(rating),
         review = paste(title, review_text))
table(reviews$rating)
```

    ## 
    ##    1    2    3    4    5 
    ## 1263  778 1731 3252 6217

Title and text are joined. For fastText the text is lower-cased, Spanish
stop words (`stopwords-iso`, 732 words) are removed, and only letters
and digits are kept.

``` r
reviews$textmining <- reviews$review %>%
  tolower() %>%
  tm::removeWords(stopwords::stopwords("es", source = "stopwords-iso")) %>%
  gsub("[^[:alpha:][:digit:][:blank:]]", " ", .) %>%
  gsub("\\s{2,}", " ", .) %>%
  trimws()
```

Helpers to train fastText (via `fastrtext`) and evaluate it on a
held-out test set. Every split is stratified on the target (80/20).
Training uses one thread so results are reproducible.

``` r
train_fasttext <- function(train, target, params) {
  file_text  <- tempfile()
  file_model <- tempfile()
  writeLines(paste0("__label__", train[[target]], " ", train$textmining), con = file_text)
  execute(commands = c("supervised", "-input", file_text, "-output", file_model, params,
                       "-thread", 1, "-verbose", 0))
  load_model(paste0(file_model, ".bin"))
}

predict_fasttext <- function(model, data, levels) {
  factor(names(unlist(predict(model, sentences = data$textmining))), levels = levels)
}

class_metrics <- function(pred, truth) {
  cm <- caret::confusionMatrix(pred, truth)
  by_class <- if (is.matrix(cm$byClass)) cm$byClass else t(as.matrix(cm$byClass))
  res <- data.frame(Class = if (is.matrix(cm$byClass)) sub("Class: ", "", rownames(by_class)) else levels(truth)[1],
                    `Balanced accuracy` = by_class[, "Balanced Accuracy"], F1 = by_class[, "F1"],
                    Sensitivity = by_class[, "Sensitivity"], Specificity = by_class[, "Specificity"],
                    check.names = FALSE, row.names = NULL)
  list(table = res, accuracy = cm$overall[["Accuracy"]], kappa = cm$overall[["Kappa"]], cm = cm)
}

plot_confusion <- function(pred, truth, title) {
  autoplot(yardstick::conf_mat(table(Prediction = pred, Truth = truth)), type = "heatmap") +
    scale_fill_gradient(low = "white", high = "dodgerblue4") +
    labs(title = title) +
    theme(legend.position = "none")
}

stratified_split <- function(data, target, seed = 213) {
  set.seed(seed)
  idx <- caret::createDataPartition(y = data[[target]], times = 1, p = 0.8, list = FALSE)
  list(train = data[idx, ], test = data[-idx, ])
}
```

## 2.1 Five-level rating

``` r
split1 <- stratified_split(reviews, "rating")
c(train = nrow(split1$train), test = nrow(split1$test))
```

    ## train  test 
    ## 10595  2646

``` r
model1 <- train_fasttext(split1$train, "rating",
                         c("-dim", 100, "-t", 0.0002, "-lr", 0.04, "-ws", 16, "-epoch", 70, "-minCount", 2))
```

``` r
pred1 <- predict_fasttext(model1, split1$test, levels(reviews$rating))
m1 <- class_metrics(pred1, split1$test$rating)
show_table(m1$table)
```

| Class | Balanced accuracy |    F1 | Sensitivity | Specificity |
|:------|------------------:|------:|------------:|------------:|
| 1     |             0.848 | 0.679 |       0.742 |       0.953 |
| 2     |             0.609 | 0.292 |       0.245 |       0.973 |
| 3     |             0.672 | 0.445 |       0.408 |       0.937 |
| 4     |             0.621 | 0.422 |       0.383 |       0.859 |
| 5     |             0.775 | 0.774 |       0.830 |       0.720 |

``` r
c(accuracy = m1$accuracy, kappa = m1$kappa)
```

    ##  accuracy     kappa 
    ## 0.6224490 0.4369393

``` r
plot_confusion(pred1, split1$test$rating, "Five-level rating")
```

![](text-mining-sentiment_files/figure-gfm/rating-model-1.png)<!-- -->

Ratings 1 and 5 are recognised well; the middle levels (2, 3, 4) are
often confused with their neighbours. Grouping them into sentiment
should help.

## 2.2 Three-class sentiment

Negative for ratings below 3, neutral for 3 and positive above 3.

``` r
reviews$sentiment <- factor(case_when(
  as.integer(as.character(reviews$rating)) < 3 ~ "negative",
  as.integer(as.character(reviews$rating)) == 3 ~ "neutral",
  TRUE ~ "positive"
), levels = c("negative", "neutral", "positive"))
table(reviews$sentiment)
```

    ## 
    ## negative  neutral positive 
    ##     2041     1731     9469

``` r
split2 <- stratified_split(reviews, "sentiment")
model2 <- train_fasttext(split2$train, "sentiment",
                         c("-dim", 100, "-t", 0.0002, "-lr", 0.1, "-ws", 5, "-epoch", 50, "-minCount", 5))
```

``` r
pred2 <- predict_fasttext(model2, split2$test, levels(reviews$sentiment))
m2 <- class_metrics(pred2, split2$test$sentiment)
show_table(m2$table)
```

| Class    | Balanced accuracy |    F1 | Sensitivity | Specificity |
|:---------|------------------:|------:|------------:|------------:|
| negative |             0.855 | 0.740 |       0.765 |       0.945 |
| neutral  |             0.651 | 0.402 |       0.376 |       0.926 |
| positive |             0.858 | 0.921 |       0.926 |       0.789 |

``` r
c(accuracy = m2$accuracy, kappa = m2$kappa)
```

    ##  accuracy     kappa 
    ## 0.8292406 0.6147851

``` r
plot_confusion(pred2, split2$test$sentiment, "Three-class sentiment")
```

![](text-mining-sentiment_files/figure-gfm/sentiment3-model-1.png)<!-- -->

Much better than the five-level model. Neutral reviews remain the
hardest class.

## 2.3 Binary sentiment (negative vs positive)

Neutral reviews are dropped.

``` r
reviews_bin <- reviews %>%
  filter(sentiment != "neutral") %>%
  mutate(sentiment = factor(sentiment, levels = c("negative", "positive")))
table(reviews_bin$sentiment)
```

    ## 
    ## negative positive 
    ##     2041     9469

``` r
split3 <- stratified_split(reviews_bin, "sentiment")
model3 <- train_fasttext(split3$train, "sentiment",
                         c("-dim", 20, "-t", 0.0001, "-lr", 0.01, "-ws", 5, "-epoch", 20, "-minCount", 2))
```

``` r
test3 <- split3$test
test3$predict <- predict_fasttext(model3, test3, levels(reviews_bin$sentiment))
m3 <- class_metrics(test3$predict, test3$sentiment)
show_table(data.frame(Accuracy = m3$accuracy, Kappa = m3$kappa,
                      Sensitivity = m3$cm$byClass[["Sensitivity"]], Specificity = m3$cm$byClass[["Specificity"]]))
```

| Accuracy | Kappa | Sensitivity | Specificity |
|---------:|------:|------------:|------------:|
|    0.958 |  0.85 |       0.836 |       0.984 |

``` r
p_conf_bin <- plot_confusion(test3$predict, test3$sentiment, "Binary sentiment (fastText)")
p_conf_bin
```

![](text-mining-sentiment_files/figure-gfm/sentiment2-model-1.png)<!-- -->

Sensitivity is measured on the negative class: most errors are negative
reviews predicted as positive, the majority class.

## 2.4 Summary

``` r
fasttext_summary <- data.frame(
  Target = c("Rating (5 levels)", "Sentiment (3 classes)", "Sentiment (2 classes)"),
  Accuracy = c(m1$accuracy, m2$accuracy, m3$accuracy),
  Kappa = c(m1$kappa, m2$kappa, m3$kappa),
  `Mean balanced accuracy` = c(mean(m1$table$`Balanced accuracy`), mean(m2$table$`Balanced accuracy`),
                               m3$cm$byClass[["Balanced Accuracy"]]),
  check.names = FALSE
)
show_table(fasttext_summary)
```

| Target                | Accuracy | Kappa | Mean balanced accuracy |
|:----------------------|---------:|------:|-----------------------:|
| Rating (5 levels)     |    0.622 | 0.437 |                  0.705 |
| Sentiment (3 classes) |    0.829 | 0.615 |                  0.788 |
| Sentiment (2 classes) |    0.958 | 0.850 |                  0.910 |

# 3. Auditing the binary classifier’s errors with BETO

The reviews the binary fastText model got wrong are passed to
[`finiteautomata/beto-sentiment-analysis`](https://huggingface.co/finiteautomata/beto-sentiment-analysis),
a Spanish BERT (BETO) fine-tuned for sentiment on the TASS 2020 corpus,
which returns NEG, NEU or POS. The model reads the original review
(title and text, with punctuation and stop words), since a transformer
uses that context; long reviews are truncated to 512 tokens.

``` r
fasttext_errors <- test3 %>% filter(predict != sentiment)
nrow(fasttext_errors)
```

    ## [1] 97

Python setup: `reticulate::py_require()` (reticulate 1.41 or later)
creates an isolated Python environment with `transformers` and `torch`
the first time it runs, so no manual Python installation is needed.

``` r
# torch and R packages can each bring their own OpenMP runtime on macOS; allow both so R does not abort
Sys.setenv(KMP_DUPLICATE_LIB_OK = "TRUE", OMP_NUM_THREADS = "1")
py_require(c("transformers", "torch"))
transformers <- import("transformers")
torch <- import("torch")
py_config()
```

    ## python:         /Users/recorder/Library/Caches/org.R-project.R/R/reticulate/uv/cache/archive-v0/bN7FWcr4ptiujGlF/bin/python
    ## libpython:      /Users/recorder/Library/Caches/org.R-project.R/R/reticulate/uv/python/cpython-3.13.18-macos-aarch64-none/lib/libpython3.13.dylib
    ## pythonhome:     /Users/recorder/Library/Caches/org.R-project.R/R/reticulate/uv/cache/archive-v0/bN7FWcr4ptiujGlF:/Users/recorder/Library/Caches/org.R-project.R/R/reticulate/uv/cache/archive-v0/bN7FWcr4ptiujGlF
    ## virtualenv:     /Users/recorder/Library/Caches/org.R-project.R/R/reticulate/uv/cache/archive-v0/bN7FWcr4ptiujGlF/bin/activate_this.py
    ## version:        3.13.18 (main, Dec 11 2026, 14:31:11) [Clang 23.1.3 ]
    ## numpy:          /Users/recorder/Library/Caches/org.R-project.R/R/reticulate/uv/cache/archive-v0/bN7FWcr4ptiujGlF/lib/python3.13/site-packages/numpy
    ## numpy_version:  2.5.5
    ## transformers:   /Users/recorder/Library/Caches/org.R-project.R/R/reticulate/uv/cache/archive-v0/bN7FWcr4ptiujGlF/lib/python3.13/site-packages/transformers
    ## 
    ## NOTE: Python version was forced by py_require()

``` r
beto_id <- "finiteautomata/beto-sentiment-analysis"   # downloaded from the Hugging Face Hub on first use
classifier <- transformers$pipeline(task = "sentiment-analysis", model = beto_id, tokenizer = beto_id,
                                    device = if (torch$cuda$is_available()) 0L else -1L)
classifier$model$config$id2label
```

    ## $`0`
    ## [1] "NEG"
    ## 
    ## $`1`
    ## [1] "NEU"
    ## 
    ## $`2`
    ## [1] "POS"

``` r
beto_out <- classifier(fasttext_errors$review, truncation = TRUE, max_length = 512L)
fasttext_errors$beto_label <- vapply(beto_out, function(o) o$label, "")
fasttext_errors$beto_score <- vapply(beto_out, function(o) o$score, 0)

fasttext_errors <- fasttext_errors %>%
  mutate(beto_sentiment = recode(beto_label, NEG = "negative", NEU = "neutral", POS = "positive"),
         beto_verdict = case_when(beto_sentiment == "neutral" ~ "neutral",
                                  beto_sentiment == as.character(sentiment) ~ "correct",
                                  TRUE ~ "wrong"))

fasttext_errors %>% count(sentiment, beto_verdict) %>% show_table()
```

| sentiment | beto_verdict |   n |
|:----------|:-------------|----:|
| negative  | correct      |  33 |
| negative  | neutral      |  11 |
| negative  | wrong        |  23 |
| positive  | correct      |  20 |
| positive  | neutral      |   4 |
| positive  | wrong        |   6 |

``` r
p_beto <- ggplot(fasttext_errors, aes(x = sentiment, fill = beto_verdict)) +
  geom_bar() +
  scale_fill_manual(values = c(correct = "#00a862", neutral = "grey70", wrong = "#d1495b")) +
  labs(title = "BETO on the reviews fastText misclassified", x = "True sentiment", y = "Reviews", fill = "BETO") +
  theme_minimal()
p_beto
```

![](text-mining-sentiment_files/figure-gfm/beto-audit-plot-1.png)<!-- -->

Reviews that BETO also gets wrong (neutral predictions left out):

``` r
fasttext_errors %>%
  filter(beto_verdict == "wrong") %>%
  arrange(desc(beto_score)) %>%
  select(rating, sentiment, beto_sentiment, beto_score, review) %>%
  show_table()
```

| rating | sentiment | beto_sentiment | beto_score | review |
|:---|:---|:---|---:|:---|
| 5 | positive | negative | 0.999 | El personal hace que tenga las estrellas, no lo que ofrece Ha sido nuestro hotel desde el día que nos íbamos a casar, desde hace más de seis años. Entendemos los momentos que estamos pasando, pero mi marido trabaja en el buffet de.un hotel en Fuengirola y no entendemos los desajustes que hay en el servicio del hotel. 1. No hay ni un mínimo de carta para le almuerzo o la cena. 2. El buffet de desayuno no existe. Se sirve todo como una cafetería sin saber ni lo que hay o se ofrece. 3. La piscina no cuenta con servicio de tarde..solo hasta las 19.00. 4. El parking es un fastidio para el cliente, pues tienes que ir con el personal para que te diga dónde aparcar. 5. La habitación no cuenta con nada de amenities, siendo un cuatro estrellas. Esto ya viene de antes del COVID-19. Pero lo peor no es esto. Lo peor es ver que el hotel tiene… |
| 4 | positive | negative | 0.999 | POR MEJORAR aunque se aprecia una cierta reforma en general , las instalaciones denotan cierto deterioro a causa del bajo mantenimiento , puertas que cierran mal , grifos que gotean cisterna que no para , muebles y tapicerias descosidos. parkig incomodo ,caro y muy muy ruidoso. |
| 2 | negative | positive | 0.999 | Normalito Destacar la atención del personal (te dan primero las habitaciones grandes aunque viajes solo, camareros atentos) , la comida del restaurante no está mal (no hay mucha variedad) y las habitaciones correctas para el precio que tienen. Si vas por trabajo y buscas una opción barata y limpia te puede servir. |
| 1 | negative | positive | 0.999 | Maravilloso el Mirador torre sevilla El Mirador es un Lugar mágico sin duda. Vista panorámica de 360º de la ciudad con una atención exquisita del personal. Ambiente relajado y confortable en toda la estancia. Cristóbal un excelente guía. |
| 2 | negative | positive | 0.998 | No es 4\* Estuvimos 3 noches y no volveremos. La ubicación es perfecta, enfrente de la plaza de España, a media hora andando del centro. No tuvimos problemas para aparcar en la calle de detrás. En cuanto al hotel, la habitación era vieja, la cama sí que era muy cómoda y grande, tenía nevera. El baño estaba reformado y limpio. El problema es que nos encontramos cucarachas en el baño, vimos de donde salían y avisamos y nos sellaron el agujero, pero aún así nos encontramos otra al día siguiente. El personal dependiendo del turno, más o menos. El camarero genial! |
| 2 | negative | positive | 0.998 | Un quiero y no puedo A ver, siendo <objetiv@s> la pensión no está mal para pasar una noche o dos, no más. Y pasando por ahí sólo para alguna ducha y dormir, ya que te mueres de calor ahí dentro sobretodo en los lavabos compartidos: 0 ventilación y con la calor que se sabe que hace en la ciudad que menos que algun ventilador o buena ventilación en los lavabos compartidos. Por lo que hace a la habitación no se está mal pero el aire acondicionado es quizá el que Cristóbal Colón llevaba en su barco hacia las indias. El personal bastante atento y muy <maj@s> con <l@s> huéspedes. Y finalmente el comedor quizá un poco pequeño y el almuerzo normal. La ubicación es buena y relación calidad-precio es lo esperado. |
| 2 | negative | positive | 0.998 | Debería revisar el número de estrellas Una fachada y bienvenida genial para un hotel que necesita una reforma en las habitaciones y una mejora en el servicio de restauración. No muy accesible en caso de necesitar usar coche propio. Está en una zona céntrica lo que es útil para visitar la ciudad a pie pero coincide más con un hotel de 3 estrellas. |
| 2 | negative | positive | 0.998 | Sitio y precio Muy buena ubicación y muy buen precio, como es lógico todo eso nos hace imaginar el resto. No recomiendo más de una noche. Limpieza correcta, baño justo y mobiliario antiguo. Se escuchan mucho las otras habitaciones. Tiene una máquina de vending q puede ser útil. En resumen es un sitio para pasar la noche en el centro a un precio razonable sin más pretensiones. |
| 2 | negative | positive | 0.998 | Hotel muy básico. Está bien situado y, aunque es antiguo, lo mantienen limpio. Pero las habitaciones son muy pequeñas, con mobiliario antiguo y poco acogedoras. Por precio similar hay mejores hoteles de 2**, y por un poco más la oferta de 3**\* es infinitamente mejor. Carece de zonas comunes, el aire acondicionado de las habitaciones está centralizado, por lo que el cliente no puede escoger cuando encenderlo o apagarlo, el baño no tiene secador, sustituyen el sobre de gel por una pastilla de jabón, etc. En Córdoba hay muchas mejores opciones. |
| 4 | positive | negative | 0.998 | Buenísimo hasta que comimos en cafetería Buenísima hasta que decidimos comer en la cafetería. El servicio en todo el parador muy bueno, el restaurante fantástico, y decidimos tomar algo en la cafetería antes de irnos. Horrible servicio del camarero más de una hora esperando un surtido de tapas. |
| 2 | negative | positive | 0.998 | Demasiado caro No cumple las expectativas de un precio de 87.50 euros la habitación doble, sólo alojamiento. Mobiliario y decoración muy desfasados. Camas pequeñas. Situado en un barrio feo y en una calle con mucho tráfico. Tiene parking por solo 7 euros al dia, pero en la zona nos fue facil encontrar aparcamiento y tambien fue seguro. Está limpio y el personal era atento. Asi que sigue buscando por Cordoba, hay hoteles con 2 estrellas como Colon y de 3 Hotel los Gallos que son muy recomendables y mejor precio. |
| 4 | positive | negative | 0.997 | FIN DE SEMANA Estuvimos en Córdoba 3 días, el alojamiento estuvo muy bien, la atención prestada fue buena, en todo cuanto preguntamos nos dieron indicaciones correctas. Si acaso tengo alguna queja fue a la hora del pago de la estancia, ya que nos cargaron la cuenta en la tarjeta que facilitamos el día que hicimos la reserva (por teléfono) , la última noche sin nuestro consentimiento, no nos pareció lo correcto ya que no era la forma en que teníamos pensado hacerlo. Creo que fue lo único que nos decepciono |
| 1 | negative | positive | 0.997 | Ruidoso… muy ruudoso Apartamento con dos habitaciones sin calefacción, las cuales dan a una callecita, donde a primera hora de la mañana pasan todas las motos y coches de la provincia de Córdoba… a partir de las 7:30 comienza el circuito de motos y camiones😡. Del parking no puedo hablar ya que por un error involuntario de la dueña no tuvimos (está en El Centro de la ciudad y no pueden circular coches…así que …maletas y bolsos al hombro hasta el coche aparcado a las afueras de Córdoba). Cordoba precioso!!! |
| 2 | negative | positive | 0.997 | Regulero No se yo si la categoria de 4 estrellas le viene un poco grande, quizas de 3 o de 2 seria lo correcto, la comida muy reguleras, la piscina pequeña y el cemento pintado de verde para dar aspecto de cesped es lo mas, las instalaciones muy modestas y en general muy muy normalito, la playa no es que este al lado del hotel tampoco, por todo ello creo que un suficiente bajo seria la nota, en fin los hay mejores, la cuestion buscar un poco mas. |
| 2 | negative | positive | 0.996 | POR ALGUNOS ASPECTOS NO ES RECOMENDABLE NO LO RECIMIENDO Estuvo en el hotel tres días por temas de trabajo y, la conclusión es que en varioa aspectos no es recomendable. DESAYUNO: El cafe es malísimo, la bollería está muy mal horneada, la fruta…. incomestible aguada y con pinta de llevar muchas horas cortada. Al final tuve que desayunar fuera todos los días. UBICACIÓN: Para solo dir.ir no está mal, pero si tienes en cue ta que wstá al lado de un hospital y que comparten el parkeng con este y con el Mercado, se podría decir que o es lo mas encantador de Sevilla. HABITACIÓN: La limpieza es correcta, el colchón cómodo, el baño amplio y limpio. ¿ El fallo?, que la ventana era directamente a las del horpital y a los megaventiladores de aire acondicionado con su ruido correspondiente. PERSONAL: Muy atentos y… |
| 2 | negative | positive | 0.980 | LE SOBRA UNA ESTRELLA Y EL CALIFICATIVO BOUTIQUE Hotel sumamente sencillo, sin áreas confortables donde poder tomar un café y leer un libro. Las habitaciones y rl balo son correctas. A nivel general está limpio. El desayuno es francamente pobre para un 4 estrellas: Mucho almíbar y poca fruta natural. Ausencia de zumos naturales Quesos y charcutería de segunda. El calificativo “boutique” , en hosteleria se suele utilizar para describir un “hotel con encanto”. En este caso particular no lo hemos sabido encontrar por ninguna parte. Sumarizando: Relación calidad-precio bastante alejada de la óptima. Pretencioso para ser un 4 estrellas: 3 sería lo justo. De “boutique” ni hablar. Wste hotel pasa sin pena ni gloria por la hotelería malagueña. |
| 2 | negative | positive | 0.973 | Reforma urgente Pensamos que este hotel esta muy bien situado. Exteriores preciosos, el patio interior era espectacular. Sin embargo, las habitaciones necesitan una reforma urgente o, por lo menos, algo de limpieza.. |
| 2 | negative | positive | 0.969 | Ruidoso, aunque cerca de la salida de la ciudad Es un hotel económico, pero no lo considero un cuatro estrellas. Es ruidoso por estar al borde de la carretera de acceso a la ciudad. El personal de recepción es muy amable y las habitaciones muy amplias al igual que el cuarto de baño. Ideal si quieres salir sin atascos de Jaén. |
| 1 | negative | positive | 0.938 | Local mediocre Perfecta ubicación para un local de referencia en Almería….y no pasa de ser una mediocridad sin los servicios esperados. La atención al cliente brilla por su ausencia…Almería se merece una mejor imagen. |
| 2 | negative | positive | 0.890 | Decepción -Ubicación excelente. -Escuetos en información sobre el hotel y los servicios que proporciona, llegamos a las 16:30 subimos a la habitación y nos encontramos que aún no está terminada pues la limpiadora se encontraba dentro limpiando el baño. -La habitación correcta. Las camas y almohadas cómodas. -Un solo gel y champú para una habitación triple (tamaños pequeños). -Un maravilloso bloc de notas pero sin bolígrafo. -En recepción nos indican que por nuestro tipo de habitación tenemos incluido un “SPA” cuya duración es de 2 HORAS que debemos reservar con antelación y puede que sea de uso compartido (Hasta aquí todo genial) Decidimos hacer uso del mismo y nos encontramos que el “SPA” es un jacuzzi para 4 personas, un aseo, 1 ducha con la alcachofa oxidada y que baña a la… |
| 2 | negative | positive | 0.885 | Práctico Apartamento con cocina práctico y económico. Zonas de bares y pubs, en verano por la noche se nota el ruido. A 20 min en coche del centro. Supermercados cerca y la Feria de Congresos. Tiene padel pero no tenis. No tiene AA en las zonas comunes. Piscinas de adultos e infantil del 15 jun al 15 sept. A 5 min en coche del aeropuerto. |
| 4 | positive | negative | 0.878 | En general, no estaba mal. La estancia fue corta, de sólo una noche. Pero éramos un grupo de 9 y tuvimos que pagar obligatoriamente por 10 camas, decían que funcionaba así. Además, una vez que estábamos dentro de la habitación, una de las trabajadoras entró con su llave sin llamar ni siquiera, para ver qué tal estaba todo. No me pareció nada correcto, ya que estábamos cambiándonos de ropa y todo. |
| 2 | negative | positive | 0.878 | Algo decepcionante Mucho programa CLEAN & SAFE pero no ponen una simple pastilla de jabón en el baño? Lo primero que hago al llegar a la habitación es lavarme las manos. Me gustaría saber qué piensa el responsable de ese programa. Las vistas son espectaculares pero el servicio es bastante desconcertante. Esperaba más atención a los detalles para ser un 5 estrellas. Por cierto nos tocó habitación con pilar en medio (de más de un metro de diámetro) lo que te quita la mitad de las vistas, partiendo en dos el ventanal. Añádele la pantalla justo enfrente de la cama y adiós a las preciosas vistas. Te dan una llave solo por habitación por defecto, cuando habitualmente dan dos si se va en pareja o familia. Recomiendo aparcar primero (parking-1 zona roja) y luego hacer el checkin. Es una experiencia única… |
| 2 | negative | positive | 0.842 | Mal insonorizado Cuando llegamos al hotel, nos pareció un lugar con encanto. Tanto la decoración interior como exterior hace que pienses que la estancia va a ser de 5 estrellas. Nos dieron una habitación muy muy amplia. El problema fue a la hora de dormir. No estaba nada insonorizada la habitación. Podíamos escuchar las conversaciones de las habitaciones de al lado, como se abrían y cerraban las puertas de las demás habitaciones, las conversaciones d los pasillos e incluso cuándo se duchaba o tiraba de la cisterna el/la huésped de la habitación de al lado. El desayuno no estaba mal (recomendable porque no hay bares a los alrededores) poca variedad pero calidad media. Para ir al centro, si no quieres ir en tu coche, puedes ir en taxi que cuesta entre 8 y 9 euros. El parking del hotel es… |
| 5 | positive | negative | 0.825 | Playa para estudiantes!! 4 amigos, un fine perfecto para universitarios, economico y junto a la playa, con piscina y desayuno ilimitado para las resacas cambio de toallas a diario. es cierto que no hay aire acondicionado ni jabon, no es el ritz por que no pagas lo que vale el ritz. Mi suspenso es para la pagina muchoviaje. com, en ella especifiqué que queria 2 habitaciones con camas de matrimonio y no informaron al hotel, solo se limitan a cobrar y hacer la reserva automatica. si no piensan mantener la comunicacion con el hotel ¿por que me piden comentarios? mucjoviaje. com suspenso absoluto. |
| 1 | negative | positive | 0.760 | Potencial tremendo, desorganización extrema Decidí alojarme con mi pareja durante 7 días en este hostal, animado por las fotografías que vi de las habitaciones. Sin embargo, la experiencia no ha sido del todo satisfactoria, y en algunas ocasiones, poco profesional. Ante todo, destaco tanto el precio como la localización. Me alojé durante 7 noches por 387 € (unos 55 € por día, 28 € por persona) , un precio más que aceptable si lo comparamos con otros establecimientos. El hostal se encuentra en pleno centro histórico de Sevilla, por los que la localización es excelente. Además, el sitio tiene una decoración diáfana que lo hace muy agradable a la vista. Las habitaciones, aunque un poco pequeñas, cuentan con un baño privado. Tanto al hostal como a las habitaciones se accede marcando un código, lo cual me parece muy innovador.… |
| 2 | negative | positive | 0.718 | Decepción Me he alojado en este “hotel” durante 2 noches, dejándome llevar por su calificación de Traveller’s choice 2012 de Tripadvisor. Para empezar, me gustaría precisar que debido a sus instalaciones, no se trata de un hotel convencional, yo lo calificaría más como hostal, ya que ocupa una planta de un edificio de viviendas. Bajo mi punto de vista, el principal punto negativo es la falta de seriedad y de imagen que da el establecimiento. Al parecer, se trata de un negocio familiar, y lo mismo te atiende en recepción la cuñada, cuyos conocimientos de inglés son absolutamente inexistentes a juzgar por cómo intentó dar indicaciones a un matrimonio extranjero, como su hermana con el bebé en brazos -cuyos movimientos en el mostrador limitaba considerablemente-, como el suegro, cuyos conocimientos de inglés no pude valorar pero debido a su edad -y a su capacidad auditiva- no sé hasta qué punto es apropiado que esté al frente de una recepción. Pero lo que más me llamó la atención fue la “oportuna” observación del recepcionista de turno (éste ya no sé si sería el sobrino o el yerno) sobre lo tarde que salía de mi habitación, apuntando convenientemente que pensaba que ya no quedaría nadie en el establecimiento a esas horas (eran las 13:00). Como si esto fuera de su incumbencia. Y para más inri, hizo el comentario cuando había más gente en recepción. Respecto de las instalaciones, las habitaciones son de un tamaño ajustado, las camas son algo pequeñas para mi gusto, el armario es pequeño, y no tiene minibar. El baño es pequeño pero suficiente, y el aislamiento acústico es aceptable para unas instalaciones de esta categoría. Como punto a favor, tiene wifi gratis y el precio es razonable. La ubicación está algo alejada del centro, pero es fácil aparcar y está bien comunicado tanto con el centro como con la Alhambra gracias a sendas paradas de autobús a 5 minutos del establecimiento. Además pueden proporcionarte la entrada para la Alhambra. |
| 1 | negative | positive | 0.543 | Pesimo En nuestro viaje para visitar los patios buscamos un hotel céntrico y seguro en los tiempos que estamos. Primero nos encontramos la cama arrugada con signos de que alguien estuvo sentado antes, el baño sin precintar y una pastilla de jabón utilizada en el lavabo, una toalla de mano y una de ducha (para dos personas) el secador con churretes de no limpiarse en su vida, la ducha se salía por todos los sitios. Y el tamaño de la habitación de 154 euros deja mucho que desear. Para destacar algo el desayuno está bastante bien. Volveremos a la ciudad pero evidentemente no a este hotel. |
| 2 | negative | positive | 0.501 | Habitación individual o nicho. El hotel tiene una buena ubicación. Tiene un hall agradable y un personal eficiente, además el desayuno es de bastante calidad y variado. Cogí una habitación individual, dado que dentro de los altos precios que tenia el hotel era lo más razonable para una habitación por visita de trabajo. La sorpresa fue cuando vi que se trataba de una caja de zapatos. Interior, con poca luz, espacios angostos, la puerta del baño golpeaba con el inodoro… sinceramente nada recomendable. Creo que el precio era muy superior a lo recibido. |

Many of the remaining errors are reviews that mix praise and complaints,
or whose star rating does not match the tone of the text. Those cases
are hard for both a bag-of-words model and a sentence-level classifier.

# 4. Figures for the README

``` r
fig_dir <- here("figures")
dir.create(fig_dir, showWarnings = FALSE)
save_fig <- function(plot, file, width = 8, height = 5) {
  ggsave(file.path(fig_dir, file), plot, width = width, height = height, dpi = 150, bg = "white")
}

save_fig(p_cooc, "cooccurrence-network.png", width = 9, height = 7)
save_fig(p_tsne, "glove-tsne.png", width = 9, height = 8)
save_fig(p_conf_bin, "confusion-binary.png", width = 5, height = 4)
save_fig(p_beto, "beto-audit.png", width = 7, height = 4.5)
```

# 5. Session info

``` r
sessionInfo()
```

    ## R version 4.6.1 (2026-06-24)
    ## Platform: aarch64-apple-darwin23
    ## Running under: macOS Golden Gate 27.2.1
    ## 
    ## Matrix products: default
    ## BLAS:   /Library/Frameworks/R.framework/Versions/4.6/Resources/lib/libRblas.0.dylib 
    ## LAPACK: /Library/Frameworks/R.framework/Versions/4.6/Resources/lib/libRlapack.dylib;  LAPACK version 3.12.1
    ## 
    ## locale:
    ## [1] en_US.UTF-8/en_US.UTF-8/en_US.UTF-8/C/en_US.UTF-8/en_US.UTF-8
    ## 
    ## time zone: Europe/Madrid
    ## tzcode source: internal
    ## 
    ## attached base packages:
    ## [1] stats     graphics  grDevices utils     datasets  methods   base     
    ## 
    ## other attached packages:
    ##  [1] reticulate_1.47.0 yardstick_1.5.0   fastrtext_0.3.4   DT_0.34.0        
    ##  [5] visNetwork_2.1.4  ggiraph_0.9.9     ggrepel_0.9.8     Rtsne_0.17       
    ##  [9] text2vec_0.6.6    ggraph_2.2.2      igraph_2.3.4      textrank_0.3.1   
    ## [13] udpipe_0.8.16     lattice_0.23-1    knitr_1.52        lubridate_1.9.5  
    ## [17] forcats_1.0.1     stringr_1.6.0     purrr_1.2.2       readr_2.2.0      
    ## [21] tidyr_1.3.2       tibble_3.3.1      ggplot2_4.0.3     tidyverse_2.0.0  
    ## [25] dplyr_1.2.1       here_1.0.2       
    ## 
    ## loaded via a namespace (and not attached):
    ##  [1] gridExtra_2.3.1         rlang_1.3.0             magrittr_2.0.5         
    ##  [4] otel_0.2.0              compiler_4.6.1          reshape2_1.4.5         
    ##  [7] png_0.1-9               systemfonts_1.3.6       vctrs_0.7.3            
    ## [10] pkgconfig_2.0.3         crayon_1.5.3            fastmap_1.2.0          
    ## [13] labeling_0.4.3          rmarkdown_2.32          prodlim_2026.03.11     
    ## [16] tzdb_0.5.0              ragg_1.5.2              xfun_0.62              
    ## [19] cachem_1.1.0            jsonlite_2.0.0          recipes_1.4.0          
    ## [22] mlapi_0.1.1             tweenr_2.0.3            parallel_4.6.1         
    ## [25] stopwords_2.3           R6_2.6.1                stringi_1.8.9          
    ## [28] RColorBrewer_1.1-3      parallelly_1.50.0       rpart_4.1.27           
    ## [31] Rcpp_1.1.2              assertthat_0.2.1        iterators_1.0.14       
    ## [34] future.apply_1.21.0     nnet_7.3-20             splines_4.6.1          
    ## [37] Matrix_1.7-5            timechange_0.4.0        tidyselect_1.2.1       
    ## [40] rstudioapi_0.19.0       yaml_2.3.12             viridis_0.6.5          
    ## [43] timeDate_4052.112       codetools_0.2-20        listenv_1.1.0          
    ## [46] plyr_1.8.9              withr_3.0.3             S7_0.2.2               
    ## [49] evaluate_1.0.5          future_1.83.0           survival_3.8-6         
    ## [52] polyclip_1.10-7         xml2_1.6.0              pillar_1.11.1          
    ## [55] stats4_4.6.1            foreach_1.5.2           NLP_0.3-3              
    ## [58] generics_0.1.4          rprojroot_2.1.1         float_0.3-4            
    ## [61] hms_1.1.4               scales_1.4.0            globals_0.20.0         
    ## [64] rsparse_0.5.3           class_7.3-23            RhpcBLASctl_0.23-42    
    ## [67] glue_1.8.1              slam_0.1-57             gdtools_0.6.0          
    ## [70] tools_4.6.1             tm_0.7-20               data.table_1.18.6.1    
    ## [73] gower_1.0.2             graphlayouts_1.3.1      tidygraph_1.3.1        
    ## [76] grid_4.6.1              ipred_0.9-16            nlme_3.1-169           
    ## [79] ggforce_0.6.0           cli_3.6.6               textshaping_1.1.0      
    ## [82] fontBitstreamVera_0.1.1 viridisLite_0.4.3       lava_1.11              
    ## [85] gtable_0.3.6            digest_0.6.39           fontquiver_0.2.1       
    ## [88] wordcloud_2.6           caret_7.1-0             lgr_0.5.2              
    ## [91] htmlwidgets_1.6.4       farver_2.1.2            memoise_2.0.1          
    ## [94] htmltools_0.5.9         lifecycle_1.0.5         hardhat_1.4.4          
    ## [97] fontLiberation_0.1.0    MASS_7.3-65
