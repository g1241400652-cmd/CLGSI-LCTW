"""Local input metadata and run summaries. This module only uses the standard library."""
from pathlib import Path
from statistics import stdev


def local_record(config, args, datasets, seed):
    record = dict(config, seed=seed, method=args.method, max_epochs=40)
    record.update(dataPath=str(args.data.resolve()), bert_snapshot=str(args.bert.resolve()),
                  split_sizes={k: len(v) for k, v in datasets.items()},
                  protocol='primary_clgsi', seed_list=list(args.seeds))
    return record


def check_output(args):
    target = Path(args.output) / args.dataset / args.method
    path = target / "mean_metrics.json"
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Each run needs a unique seed")
    if path.exists() or any((target / str(seed)).exists() for seed in args.seeds):
        raise FileExistsError("Existing run or summary. Use a fresh --output directory.")
    return path


def sample_sd(results):
    return {name: stdev(r["test"][name] for r in results) if len(results) > 1 else None
            for name in results[0]["test"]}
