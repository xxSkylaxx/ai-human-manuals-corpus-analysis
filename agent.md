# Project guide for research agents

## Purpose and working conventions

This project compares English software manuals written by AI and human authors. It examines linguistic features, technical writing conventions, readability, and stylistic distance. The unit of comparison is a **matched pair of manuals**.

- Respond in Traditional Chinese by default. Write research reports and figure interpretations in parallel Traditional Chinese and English unless the user requests another format. This guide is English-only by request.
- Keep reproducible Python scripts in the project root. Store analysis tables, figures, and bilingual Markdown reports in the corresponding results directory. Use relative paths anchored to the script location, UTF-8 for Markdown, and UTF-8 with BOM for CSV exports.
- Preserve source files, research notes, and reviewed annotations. Run experiments in a separate working copy or a new results directory. Several scripts overwrite existing exports, and some run at import time.
- Consult the four PDFs in `research_notes_261220/` for the research questions, methods, literature, analysis, and discussion when drafting thesis material. Flag any discrepancies between the notes, code, and current results.

## Corpus and preflight

The current inputs are `ai_human_manual_corpora/AI subcorpus.csv` and `ai_human_manual_corpora/Human subcorpus.csv`. The folder also contains `Master corpus.csv` and individual text files. Use the two subcorpus CSVs for replication. Loading the master file alongside them would duplicate observations.

The source-reading scripts use the current underscored directory name. Older reports may mention the original folder name with spaces. Keep the original corpus in place. See README.md for installation instructions after cloning.

Run these checks from the project root in PowerShell.

```powershell
Test-Path -LiteralPath ai_human_manual_corpora
Get-ChildItem -Path ai_human_manual_corpora -Filter '*subcorpus.csv' | Get-FileHash -Algorithm SHA256
$python = Join-Path $HOME 'anaconda3\python.exe'
& $python -X utf8 -c "import sys, spacy, numpy, matplotlib, en_core_web_sm as model; print(sys.version, spacy.__version__, model.__version__, numpy.__version__, matplotlib.__version__)"
```

The original SHA-256 prefixes are `1b384fbd946377f0` for AI and `ab47bd3099ea3556` for Human. If the files or NLP model change, review index-based corrections and validation labels before reusing them. Keep integrity checks enabled.

Each CSV has the columns `ID, Pair_ID, Software, Task, Author, Text`. Expect 20 AI texts (A001–A020), 20 human texts (H001–H020), and exactly one text from each group per Pair_ID. Join by Pair_ID and verify software and task before computing differences.

| Pair IDs | Task |
|---|---|
| P001–P005 | Installation |
| P006–P010 | Configuration and Setting |
| P011–P015 | Feature Operation |
| P016–P020 | Troubleshooting |

Eight software products recur across tasks. Matching does not guarantee identical content coverage. H002, H008, and H012 contain merged words in the REAPER source material. H016 includes code and error messages. Document cleaning decisions and retain the original text for concordance checks.

## Runtime and analysis order

The existing Windows workflow uses Anaconda Python 3.12, spaCy 3.8.5, en_core_web_sm 3.8.0, NumPy, and Matplotlib. Local installations of wordfreq 3.1.1 and CMUdict 1.1.1 are excluded from Git. The readability script reads `.readability_lib/cmudict/data/cmudict.dict` directly.

Use the order below for a full rebuild after the preflight. For a targeted update, run just the relevant scripts and their affected downstream analyses. Check each exit code before continuing.

| Script | Output directory | Inputs and decisions |
|---|---|---|
| `lexical_diversity.py` | `lexical_results/` | Raw CSVs. Surface-form TTR and MATTR with windows 25, 50, and 100. MATTR-50 is primary. |
| `terminology.py` | `terminology_results/` | Raw CSVs. One selected concept per pair. P004 is ineligible, leaving 19 pairs. |
| `density_modifiers.py` | `density_results/` | Raw CSVs. Shared spaCy cleaning, token export, lexical density, and modifier screens. |
| `lexical_frequency.py` | `frequency_results/` | Density exports and wordfreq. Use the Content_no_PROPN view for the main analysis. |
| `pos_syntax.py` | `syntax_results/` | Raw CSVs and density exports. POS, SVO, imperatives, reader address, and syntactic homogeneity. |
| `phrasal_verbs.py` | `phrasal_results/` | Raw CSVs. Review prt candidates and use validated rates. |
| `negation.py` | `negation_results/` | Raw CSVs and syntax sentences. Use Core for explicit negatives. |
| `personal_pronouns.py` | `pronoun_results/` | Raw CSVs. Use the later context-reviewed person counts for pronoun claims. |
| `sentence_length.py` | `sentence_length_results/` | Raw CSVs and syntax helpers. Use Reviewed after boundary corrections. |
| `voice.py` | `voice_results/` | Raw CSVs and reviewed sentences. Main active share uses only active and passive main clauses. |
| `politeness.py` | `politeness_results/` | Raw CSVs, density word counts, and voice sentences. Separate marker frequency from excessive use. |
| `readability.py` | `readability_results/` | Voice sentences, reviewed sentence metadata, and pronunciation dictionary. FRE is primary, with FKGL and CLI as checks. |
| `style_distance.py` | `style_distance_results/` | Eight document tables listed below. Exports raw and standardized matrices, distances, and robustness checks. |
| `style_pca.py` | `style_distance_results/pca/` | Distance exports. Regenerates scores, components, loadings, projected distances, and PNG/SVG figures. |

For example, to regenerate the stylistic analysis from existing document tables in a working copy, run the following after setting `$python` above.

```powershell
& $python -X utf8 style_distance.py
if ($LASTEXITCODE -ne 0) { throw 'Check the source tables before PCA.' }
& $python -X utf8 style_pca.py
if ($LASTEXITCODE -ne 0) { throw 'Inspect the PCA checks.' }
```

Most Markdown reports are maintained separately. After recalculation, reconcile tables, narrative, captions, and both language versions. Review hard-coded plot labels and axis limits if the corpus changes.

## Statistical and linguistic conventions

- Give each document equal weight in the primary comparison. Label pooled counts separately. Report the denominator for every percentage and normalized frequency. Use AI minus Human for signed differences.
- The default test is a two-sided exact paired sign test excluding ties. Report pair counts in both directions and ties. Where applicable, use 20,000 paired percentile bootstrap resamples with seed 2026 for the mean difference. The test assesses direction, while the interval also reflects magnitude.
- Report raw p-values as exploratory unless a correction is stated. The POS family has 14 categories. Only VERB and PRON passed the original Bonferroni threshold of .05/14. A nonsignificant result does not establish equivalence.
- For paired Cohen’s d_z, divide the mean paired difference by the sample SD of differences, retaining zero differences. Rank by absolute magnitude and preserve the sign. Never apply d_z thresholds to stylistic distances.
- `significance_tests.csv` is a saved inventory of 243 comparisons assembled before readability and PCA. No standalone generator is currently present. `effect_sizes.py` reads this inventory and original tables to write `effect_sizes_all.csv`, `effect_sizes_main.csv`, and the bilingual ranking. Update the inventory, data mappings, and labels together before extending its scope. The 40 highlighted measures include overlapping outcomes and complementary voice proportions.
- Preserve analysis-specific tokenization. The diversity analysis retains stopwords and inflected forms. The shared spaCy filter excludes punctuation, spaces, symbols, numbers, and tokens without letters. Readability uses orthographic words and pronunciation overrides. Higher FRE indicates easier reading, while lower FKGL and CLI indicate lower estimated reading grades.
- Distinguish observed frequencies from judgments about convention adherence. Keep contextual decisions traceable to document and token or sentence IDs. Describe AI-assisted review accurately. Independent human annotation and reader comprehension testing have not been established.

## Adopted stylistic model

The study uses eight equally weighted domains with 23 features. Preserve these choices for replication. Label any alternate specification separately.

| Source directory | Columns |
|---|---|
| `lexical_results` | MATTR50 |
| `density_results` | Density |
| `frequency_results` | MeanZipf, AtLeast5, Letters, Long7 |
| `syntax_results` | PROPN, VERB, AUX, ADV, ADP, DET, PRON, SCONJ |
| `phrasal_results` | Validated |
| `negation_results` | Core |
| `sentence_length_results` | Mean, Median, Le10, Gt20 |
| `readability_results` | FRE, FKGL, CLI |

1. Standardize each column across all 40 documents using the sample SD. Each feature in a domain of k features receives weight 1/(8k). Readability was retained by research design, despite nonsignificant sign tests.
2. Compute weighted Euclidean distance between group centroids. Also compute each matched distance and summarize the 20 distances separately. Domain contributions are shares of squared distance. Correlated domains can overlap.
3. For PCA, multiply each standardized column by the square root of its weight, then use SVD without rescaling. Fit once across all documents. Use that projection for all four task panels. PC1 points toward higher Le10 and PC2 toward higher CLI.
4. Treat PCA and fixed-feature permutation results as exploratory. Some features were selected using this sample. Repeated software products and data-dependent selection limit independent inference. Separation does not establish authorship classification accuracy or writing quality.

## Replication checks

Use these as checks on the original snapshot. Investigate discrepancies before updating any reference values.

| Check | Expected result |
|---|---|
| Full-text spaCy words, AI / Human | 9,213 / 10,323 |
| Original syntax sample / reviewed sample | 1,317 / 1,335 sentences |
| Reviewed sentences, AI / Human | 759 / 576 |
| Readability words, AI / Human | 8,025 / 8,679 |
| Standardized matrix and total feature weight | 40 × 23 and 1.0 |
| Centroid distance / mean matched distance | 0.949 / 1.376 |
| PC1 / PC2 / cumulative variance | 40.41% / 18.01% / 58.42% |
| Projected centroid distance / squared centroid separation retained | 0.912 / 92.45% |

Verify that domain shares sum to 100%, all full-dimensional PCA distances reproduce their source distances, and figures display all observations without clipping. When reporting results, link the script, bilingual report, and relevant data or figures. State what was rerun and any remaining limitations.
