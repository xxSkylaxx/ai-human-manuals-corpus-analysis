# 文體距離的主成分分析 | Principal component analysis of manual style

![文體總覽 / Overview](PCA_overview.png)

**圖 1｜AI 與 Human 手冊的加權 PCA。** 藍色圓點為 AI，橘色三角形為 Human，空心菱形為各組中心。圖中標示 P018 兩篇手冊及 PC1 最高、PC2 最低的文本。兩組主要沿水平軸分開，分布仍有重疊。

**Figure 1. Weighted PCA of AI and human manuals.** Blue circles represent AI manuals, orange triangles represent human manuals, and open diamonds mark group centroids. Labels identify pair P018 and the documents with the highest PC1 and lowest PC2 scores. The groups separate mainly along PC1, with some overlap.

| 主成分 / Component | 解釋變異 / Variance explained | AI 中心 / Centroid | Human 中心 / Centroid |
|---|---:|---:|---:|
| PC1 | 40.41% | 0.456 | −0.456 |
| PC2 | 18.01% | −0.019 | 0.019 |

**橫軸主要反映句長及詞彙密度。** PC1 與平均句長（r = −.916）、超過 20 詞的句子比例（−.915）呈負相關，與不超過 10 詞的句子比例（+.851）、詞彙密度（+.776）呈正相關。右側手冊傾向用較短的句子和較高比例的內容詞。

**The horizontal axis mainly reflects sentence length and lexical density.** PC1 correlated negatively with mean sentence length (r = −.916) and the share of sentences over 20 words (−.915), and positively with the share of sentences up to 10 words (+.851) and lexical density (+.776). Manuals on the right tended to use shorter sentences and a higher proportion of content words.

**縱軸主要反映公式估計的閱讀難度和字長。** PC2 與 Coleman–Liau Index（+.859）、平均內容詞字長（+.740）呈正相關，與 Flesch Reading Ease（−.810）呈負相關。兩組 PC2 平均值接近，但各組內部仍有差異。

**The vertical axis mainly reflects estimated reading difficulty and word length.** PC2 correlated positively with the Coleman–Liau Index (+.859) and mean content-word length (+.740), and negatively with Flesch Reading Ease (−.810). Mean PC2 scores were similar despite variation within each group.

![配對圖 / Matched pairs](PCA_pairs.png)

**圖 2｜按任務分組的配對手冊。** 各面板共用同一個 PCA 與座標尺度。線段連接相同軟體和任務的手冊，編號 01–20 對應 P001–P020。20 對的 AI 均位於配對 Human 的右側，跨配對仍會重疊。例如 A018 落在整體原點左側，但其 PC1 仍高於 H018。

**Figure 2. Matched manuals by task.** All panels use the same PCA and scales. Lines connect manuals matched by software and task. Numbers 01–20 correspond to P001–P020. Every AI manual lies to the right of its human counterpart, although the groups overlap across pairs. For example, A018 lies left of zero but has a higher PC1 score than H018.

## 方法與限制 | Methods and limits

以原分析 40 篇手冊的 23 項標準化指標為輸入。對含 k 項指標的面向，每欄乘以 √(1/(8k))，保留八面向等權距離。以奇異值分解求共同主成分，不再逐欄縮放。以短句比例和 CLI 正向分別定向 PC1 和 PC2。主成分正負號可以翻轉，不影響距離。

PCA used 23 standardized features from 40 manuals. Each column in a domain of k features was multiplied by √(1/(8k)) to preserve the original eight-domain weighting. Singular value decomposition was applied without further scaling. PC1 and PC2 were oriented positively toward short-sentence share and CLI respectively. Reversing signs leaves distances unchanged.

前兩軸解釋全部文本變異的 **58.42%**。組中心距離從全維度的 **0.949** 投影為 **0.912**，保留 **92.45% 的組中心平方距離**。兩個百分比的分母不同，個別線段可能縮短更多。前次 MATTR 的平方距離占比最大，PC1 卻與句長最相關，因為 PCA 尋找全部文本變異最大的方向，前次排名則比較兩組平均差。先前部分指標依此資料的顯著性篩選，圖形只作探索性描述，不能據此推斷分類準確率或寫作品質。

The first two components captured **58.42% of total variation**. The centroid distance decreased from **0.949** in full space to **0.912** in projection, retaining **92.45% of squared centroid separation**. Individual pair distances may shrink more. MATTR contributed most to the original squared centroid gap, whereas sentence length correlated most strongly with PC1. PCA maximizes variation across all documents, while the earlier ranking compared group means. Prior selection used some results from this sample, so these plots are exploratory and establish neither classification accuracy nor writing quality.

執行 / Run `python style_pca.py` (NumPy, Matplotlib). [座標 / Scores](scores.csv) · [變異 / Components](components.csv) · [權重、相關與特徵向量 / Weights, correlations and eigenvectors](loadings.csv) · [距離 / Projection](projection.csv)
