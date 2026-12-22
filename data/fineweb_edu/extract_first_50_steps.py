#!/usr/bin/env python3
"""Save the first optimizer-step batches by replaying nanoGPT's CPU sampling RNG."""

import argparse
import hashlib
import json
import pickle
import runpy
import sys
from pathlib import Path

import numpy as np
import torch


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True,
                        help="Prepared Fineweb data containing the full train.bin and val.bin")
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be positive")

    source_dir = args.source_dir.resolve()
    output_dir = Path(__file__).resolve().parent
    repo_dir = output_dir.parents[1]
    sys.path.insert(0, str(repo_dir))
    from model import GPT, GPTConfig

    config = runpy.run_path(repo_dir / "config/train_fineweb_50m_300k_lr2e-2.py")
    with (output_dir / "meta.pkl").open("rb") as handle:
        metadata = pickle.load(handle)
    vocab_size = metadata["vocab_size"]
    source_manifest_path = source_dir / "full_dataset_manifest.json"
    if not source_manifest_path.is_file():
        source_manifest_path = source_dir / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    assert source_manifest["vocab_size"] == vocab_size
    block_size = config["block_size"]
    micro_batch = config["micro_batch"]
    gradient_accumulation = config["gradient_accumulation_steps"] // 4
    eval_interval = config["eval_interval"]
    eval_iters = config["eval_iters"]
    train = np.memmap(source_dir / "train.bin", dtype=np.uint32, mode="r")
    val = np.memmap(source_dir / "val.bin", dtype=np.uint32, mode="r")
    assert len(train) == source_manifest["train"]["tokens"]
    assert len(val) == source_manifest["val"]["tokens"]

    def sample_indices(data):
        return torch.randint(len(data) - block_size, (micro_batch,)).numpy()

    samples_dir = output_dir / f"first_{args.steps}_steps"
    samples_dir.mkdir(exist_ok=True)
    result = {
        "format": "Per-rank compressed NumPy archives; sequences include inputs and next-token labels",
        "selection": "Actual training batches from iterations 0 through 49, reconstructed from the fixed seeds",
        "recorded_during_training": False,
        "steps": args.steps,
        "iterations": [0, args.steps - 1],
        "ranks": 4,
        "physical_gpus": [3, 4, 5, 6],
        "seeds": [1337 + rank for rank in range(4)],
        "micro_batch_per_rank": micro_batch,
        "gradient_accumulation_per_rank": gradient_accumulation,
        "batch_size_global": micro_batch * gradient_accumulation * 4,
        "block_size": block_size,
        "per_rank_array_shapes": {
            "indices": [args.steps, gradient_accumulation, micro_batch],
            "sequences": [args.steps, gradient_accumulation, micro_batch, block_size + 1],
        },
        "sample_count": args.steps * gradient_accumulation * micro_batch * 4,
        "input_tokens": args.steps * gradient_accumulation * micro_batch * 4 * block_size,
        "decode": "x = sequences[..., :-1]; y = sequences[..., 1:]",
        "source": {
            "train_tokens": int(len(train)),
            "train_sha256": source_manifest["train"]["sha256"],
            "val_tokens": int(len(val)),
            "val_sha256": source_manifest["val"]["sha256"],
            "tokenizer_path": source_manifest["tokenizer_path"],
            "tokenizer_sha256": source_manifest["tokenizer_sha256"],
            "vocab_size": vocab_size,
            "full_dataset_manifest": "full_dataset_manifest.json",
            "full_dataset_verified": "full_dataset_verified.json",
        },
        "sampling": {
            "order": "One discarded training prefetch, optional rank-0 evaluation, then per-iteration micro-steps",
            "rank_0_eval_iterations": list(range(0, args.steps, eval_interval)),
            "eval_iters_per_split": eval_iters,
            "with_replacement": True,
            "torch_version": torch.__version__,
        },
        "files": {},
    }

    for rank in range(4):
        torch.manual_seed(1337 + rank)
        model = GPT(GPTConfig(
            n_layer=config["n_layer"], n_head=config["n_head"],
            n_embd=config["n_embd"], block_size=block_size,
            bias=config["bias"], vocab_size=vocab_size, dropout=config["dropout"],
        ))
        del model

        training_indices = [sample_indices(train)]
        iteration_indices = []
        windows = []
        for iteration in range(args.steps):
            if rank == 0 and iteration % eval_interval == 0:
                for _ in range(eval_iters):
                    sample_indices(train)
                for _ in range(eval_iters):
                    sample_indices(val)
            iteration_indices.extend(sample_indices(train) for _ in range(gradient_accumulation))
            indices = np.stack(iteration_indices[-gradient_accumulation:])
            assert indices.shape == (gradient_accumulation, micro_batch)
            windows.append(np.stack([
                np.asarray(train[index:index + block_size + 1], dtype=np.uint32)
                for index in indices.reshape(-1)
            ]).reshape(gradient_accumulation, micro_batch, block_size + 1))

        training_indices.extend(iteration_indices)
        assert len(training_indices) == 1 + args.steps * gradient_accumulation
        indices = np.stack(iteration_indices).reshape(args.steps, gradient_accumulation, micro_batch)
        sequences = np.stack(windows)
        assert sequences.shape == tuple(result["per_rank_array_shapes"]["sequences"])
        assert indices.shape == tuple(result["per_rank_array_shapes"]["indices"])
        assert sequences.max() < vocab_size
        assert indices.min() >= 0 and indices.max() < len(train) - block_size
        for flat_index, index in enumerate(indices.reshape(-1)):
            offset = np.unravel_index(flat_index, indices.shape)
            np.testing.assert_array_equal(sequences[offset], train[index:index + block_size + 1])
        output_path = samples_dir / f"rank{rank}.npz"
        np.savez_compressed(output_path, indices=indices, sequences=sequences)
        result["files"][str(output_path.relative_to(output_dir))] = {
            "bytes": output_path.stat().st_size,
            "sha256": sha256_file(output_path),
            "seed": 1337 + rank,
            "indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
            "max_token_id": int(sequences.max()),
        }
        print(f"Saved and verified rank {rank}: {output_path}", flush=True)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "manifest": str(manifest_path),
        "sample_count": result["sample_count"],
        "input_tokens": result["input_tokens"],
        "total_bytes": sum(entry["bytes"] for entry in result["files"].values()),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
