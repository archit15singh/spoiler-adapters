# Research instructions

Compare full tuning with a frozen backbone, tuning the last block and rank-8 query/value LoRA. The adapter rate is ten times the full tuning rate. This comparison measures whole recipes.

Follow the [fixed study protocol](https://github.com/archit15singh/goodreads-autoresearch/blob/451173e83748d85a72e9719c16152c9a69224682/cycle2/program.md). Start from the shared context-solo baseline. Edit only train.py for model changes. Each additional wave must address an observed failure or cost. Record the hypothesis before running. Keep the result ledger and document rejected changes. Preserve a single sealed evaluation across all three studies.

## Wave 2

Rank-8 LoRA reached 0.75767 versus 0.74236 for last-block tuning and 0.77744 for full tuning. Test four changes. Increase rank to 32 or expand rank 8 from query/value to query/key/value/output. Compare training the final three blocks against the final block. For a direct low-precision comparison replace the 36 frozen encoder linear weights with double-quantized NF4 via bitsandbytes 0.49.2 before applying the original rank-8 query/value recipe. Retain embedding and normalization precision, FP16 autocast and matched adapter initialization. Report failures and actual peak allocation. This measures quantized linear weights, not a four-bit checkpoint for every tensor.

## Wave 3

Increasing from one to three trainable blocks gained 0.02951 ROC-AUC, while widening LoRA gained 0.00561 over query/value rank 8. NF4 was 0.00219 below rank 8 and allocated 117 MiB more at peak. Continue from the stronger three-block parent and test four blocks, five blocks, then all six with the embedding tables still frozen. The hypothesis is that the embedding tables can remain fixed with little loss. Stop for four consecutive misses including the NF4 comparison, or at 12 variants.

## Wave 4

Tuning six blocks with frozen input embeddings reached 0.77748 compared with 0.77744 for full tuning. This retained AUC within 0.002 while removing more than half the trainable parameters. Split the six-block recipe by component. Update either the attention sublayers or the feed-forward sublayers including their corresponding normalization layers. Both retain the head. Stop at 12 variants.

## Search closed

Attention alone reached 0.76959 and feed-forward alone 0.77455. The 12-variant budget is exhausted. Freeze last6 on search AUC for replication. Treat its 0.00004 advantage over full tuning as negligible. The reason to consider this recipe is the reduction in trainable parameters.
