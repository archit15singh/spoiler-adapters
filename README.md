# How much of MiniLM needs fine-tuning to detect spoilers?

**Freezing the embedding layer reduced trainable parameters by 53% while keeping test AUC within 0.0003 of full tuning.** The paired interval includes zero. Matched NF4 LoRA cost 117 MiB more peak memory than conventional rank-eight LoRA on this small encoder. The quantization result is search-only. Attention and FFN update their respective sublayers across all six blocks.

A controlled Goodreads study using the [shared experiment protocol](https://github.com/archit15singh/goodreads-autoresearch). Academic use only. All review text, per-example predictions and model weights stay private.

## Reading the leaderboard

Last denotes tuning only the final encoder block and LastN denotes the final N blocks. These variants keep the input embedding table frozen. Frozen trains the classification head only. Rank8 and rank32 add low-rank updates to attention queries and values. Wide adds rank-eight updates to keys and output projections too. NF4 quantizes the 36 frozen encoder linear layers while preserving the rank-eight query/value adapters. The comparison uses bitsandbytes 0.49.2.

[Hypotheses and decisions](program.md) · [Ranked runs and held-out results](RESULTS.md)

## Reproduction

Each experiment uses [Karpathy's agent loop](https://github.com/karpathy/autoresearch/tree/228791fb499afffb54b46200aca536f79142f117) with a fixed one-epoch budget. The agent edits train.py and decides what to try next. Git preserves the rejected variants for comparison. The shared runner owns the split, metrics and private checkpoints. All three studies use the same reference run.

Obtain the [Goodreads files](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/) only for academic research under the [authors' terms](https://github.com/MengtingWan/goodreads). See Wan et al., [Fine-Grained Spoiler Detection from Large-Scale Review Corpora](https://aclanthology.org/P19-1248/), ACL 2019.

Clone the four repositories as siblings. Run from the shared runner directory in a private CUDA environment with the [GPU dependencies](https://github.com/archit15singh/goodreads-autoresearch/blob/2fdbd0e56eba70cece994512c430fdd49e48abb3/requirements-gpu.txt) and bitsandbytes==0.49.2 for NF4.

```sh
for repo in goodreads-autoresearch spoiler-context spoiler-losses spoiler-adapters
do
  git clone "https://github.com/archit15singh/$repo.git"
done
cd goodreads-autoresearch
git checkout 2fdbd0e56eba70cece994512c430fdd49e48abb3
bash prepare.sh
python cycle2/fresh.py
python cycle2/test_cycle.py
python cycle2/run.py context solo 42
for variant in $(cd ../spoiler-adapters && python -c 'from train import IDS; print(*IDS)')
do
  python cycle2/run.py adapters "$variant" 42
done
python cycle2/ledger.py
```

See the [joint evaluation instructions](https://github.com/archit15singh/goodreads-autoresearch/tree/2fdbd0e56eba70cece994512c430fdd49e48abb3/cycle2) for replication and holdout scoring. Every input is truncated to 128 tokens at most. Only current and earlier text is available. Reviewers can recur across works. Marked spoilers are subjective and incomplete.
