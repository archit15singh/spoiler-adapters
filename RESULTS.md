# Results

## Ranked search runs

One epoch on 50,007 training sentences. Score 40,030 search sentences (1,097 marked). The reference is the full sentence-only encoder. Seconds cover training. Memory is peak PyTorch allocation on one T4. All rows use seed 42.

|Variant|AUC|Δ vs reference|AP|Recall|FPR|Seconds|MiB|Trainable|Skipped|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|adapters-last6|0.7775|+0.0000|0.1220|0.2680|0.0499|31.03|1047|10,647,169|0|
|context-solo|0.7774|+0.0000|0.1231|0.2707|0.0498|36.01|1152|22,565,761|0|
|adapters-last5|0.7761|-0.0013|0.1206|0.2634|0.0498|29.09|900|8,872,705|0|
|adapters-last4|0.7758|-0.0016|0.1187|0.2543|0.0499|24.32|751|7,098,241|0|
|adapters-ffn|0.7745|-0.0029|0.1130|0.2616|0.0492|26.03|865|7,094,401|0|
|adapters-last3|0.7719|-0.0056|0.1135|0.2562|0.0498|21.58|602|5,323,777|0|
|adapters-attention|0.7696|-0.0079|0.1036|0.2552|0.0496|26.02|832|3,553,153|0|
|adapters-wide|0.7633|-0.0142|0.0958|0.2461|0.0498|29.82|809|147,841|0|
|adapters-rank32|0.7632|-0.0142|0.0993|0.2461|0.0499|25.88|777|295,297|0|
|adapters-rank8|0.7577|-0.0198|0.0892|0.2370|0.0491|28.02|769|74,113|0|
|adapters-nf4|0.7555|-0.0220|0.0895|0.2270|0.0494|38.96|886|74,113|0|
|adapters-last|0.7424|-0.0351|0.0815|0.2005|0.0491|14.85|306|1,774,849|0|
|adapters-frozen|0.6428|-0.1346|0.0432|0.1003|0.0492|12.15|239|385|0|

## Confirmation on 50,005 sentences

The highest search AUC among the study variants determines the challenger. Only its seed-42 checkpoint and the shared reference proceed to test in this study.

|Variant|AUC 42|AUC 17|AUC 73|Mean|Sample SD|
|---|---:|---:|---:|---:|---:|
|context-solo|0.7546|0.7587|0.7566|0.7566|0.0021|
|adapters-last6|0.7552|0.7585|0.7580|0.7572|0.0018|

## Joint sealed test

80,028 sentences across 1,276 works, with 2,547 marked spoilers. Every cutoff was chosen on search. Paired percentile intervals use 1,000 bootstrap samples of works. Miss rate is the fraction of reviews with marked spoilers where at least one was missed.

|Variant|ROC-AUC|95% interval|AP|Cutoff|Recall|FPR|Review miss rate|
|---|---:|---:|---:|---:|---:|---:|---:|
|context-solo|0.7608|[0.7453, 0.7761]|0.1141|-1.659180|0.2367|0.0478|0.9032|
|adapters-last6|0.7606|[0.7450, 0.7760]|0.1133|-1.639648|0.2379|0.0485|0.9032|

Paired ROC-AUC difference -0.0002, 95% interval [-0.0010, +0.0006].

The studies share a reference and splits. They are correlated comparisons. The intervals describe sampling uncertainty over works for fixed checkpoints. They do not cover seed variation or multiple testing.
