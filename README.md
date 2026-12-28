# AI and Human Software Manuals

This corpus study compares 20 AI-generated manuals with 20 human-written manuals matched by software and task. The four tasks cover installation, configuration, feature operation, and troubleshooting. The repository includes the corpus, Python analyses, bilingual research reports, statistical tables, and figures.

![Weighted PCA of the 40 manuals](style_distance_results/pca/PCA_overview.png)

The first two components explain 58.42% of document-level variation. The analysis uses 23 features across eight equally weighted domains. Some features were selected on this sample, so the visualization is exploratory.

## Explore the project

- [Corpus and paired metadata](ai_human_manual_corpora/) and [research notes](research_notes_261220/)
- [Statistical comparisons](統計顯著性總表_中英對照.md) and [paired effect sizes](效果量排名_中英對照.md)
- [Readability](readability_results/可讀性分析_中英對照.md), [stylistic distance](style_distance_results/文體距離分析_中英對照.md), and [PCA interpretation](style_distance_results/pca/PCA分析_中英對照.md)
- [Detailed workflow, analysis order, and replication checks](agent.md)

## Reproduce the analysis

Use Python 3.12 in an isolated environment. From the repository root in Windows PowerShell, run the following commands. The second installation places the pronunciation dictionary at the location expected by the readability script.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip install --no-deps --target .readability_lib cmudict==1.1.1
```

To regenerate the distance analysis and figures from the included document tables, run these scripts in order.

```powershell
& $python -X utf8 style_distance.py
& $python -X utf8 style_pca.py
```

For a full rebuild, follow [the script dependency table](agent.md#runtime-and-analysis-order). Run in a working copy because scripts overwrite exports. CSV and corpus text files retain their original bytes for reproducibility. Published tables and narrative reports may need separate updates when the data change.

## Data use

The corpus contains third-party software documentation. Keep this research repository private unless redistribution rights for the source materials and research notes have been confirmed.
