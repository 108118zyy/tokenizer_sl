#!/usr/bin/env python3

import argparse
import fcntl
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def atomic_pickle(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_stream(path, expected_tokens, expected_documents, vocab_size, eos_token_id):
    actual_bytes = path.stat().st_size
    expected_bytes = expected_tokens * 4
    if actual_bytes != expected_bytes:
        raise ValueError(f"{path}: {actual_bytes} bytes != expected {expected_bytes}")
    digest = hashlib.sha256()
    maximum_id = 0
    eos_count = 0
    last_token = None
    with path.open("rb", buffering=0) as handle:
        while True:
            chunk = handle.read(64 << 20)
            if not chunk:
                break
            digest.update(chunk)
            tokens = np.frombuffer(chunk, dtype="<u4")
            maximum_id = max(maximum_id, int(tokens.max()))
            eos_count += int(np.count_nonzero(tokens == eos_token_id))
            last_token = int(tokens[-1])
    if maximum_id >= vocab_size:
        raise ValueError(f"{path}: token id {maximum_id} exceeds vocab size {vocab_size}")
    if last_token != eos_token_id:
        raise ValueError(f"{path}: last token {last_token} is not EOS {eos_token_id}")
    if eos_count != expected_documents:
        raise ValueError(f"{path}: EOS count {eos_count} != document count {expected_documents}")
    return {
        "bytes": actual_bytes,
        "tokens": expected_tokens,
        "documents": expected_documents,
        "sha256": digest.hexdigest(),
        "maximum_token_id": maximum_id,
        "eos_token_count": eos_count,
        "last_token": last_token,
        "last_document_complete": True,
    }


def deterministic_file_order(files, input_root, seed):
    def key(path):
        relative = str(path.relative_to(input_root))
        return hashlib.sha256(f"{seed}:{relative}".encode()).digest()

    return sorted(files, key=key)


def open_token_output(path, committed_tokens):
    if path.is_file():
        handle = path.open("r+b")
        handle.truncate(committed_tokens * 4)
    elif committed_tokens == 0:
        handle = path.open("w+b")
    else:
        raise FileNotFoundError(f"Missing output with nonzero state: {path}")
    handle.seek(committed_tokens * 4)
    return handle


def collect_candidates(args, files, tokenizer, state, state_path):
    output_dir = args.output_dir.resolve()
    candidate_path = output_dir / "candidate.bin"
    index_path = output_dir / "candidate.index"
    candidate_handle = open_token_output(candidate_path, state["candidate_tokens"])
    if index_path.is_file():
        index_handle = index_path.open("r+b")
        index_handle.truncate((state["candidate_documents"] + 1) * 8)
    elif state["candidate_documents"] == 0:
        index_handle = index_path.open("w+b")
        index_handle.write(np.asarray([0], dtype="<u8").tobytes())
    else:
        raise FileNotFoundError(f"Missing index with nonzero state: {index_path}")
    index_handle.seek((state["candidate_documents"] + 1) * 8)
    started = time.monotonic()
    last_log = started
    initial_tokens = state["candidate_tokens"]
    target = args.train_tokens + args.val_tokens + args.candidate_margin_tokens
    done = state["candidate_tokens"] >= target

    try:
        while state["file_index"] < len(files) and not done:
            file_index = state["file_index"]
            path = files[file_index]
            parquet = pq.ParquetFile(path)
            print(
                f"Reading {path} ({file_index + 1}/{len(files)}), "
                f"skipping {state['row_offset']:,} rows",
                flush=True,
            )
            if state["row_offset"] > parquet.metadata.num_rows:
                raise ValueError(f"Row offset exceeds {path} row count")
            if state["row_offset"] == parquet.metadata.num_rows:
                state["file_index"] += 1
                state["row_offset"] = 0
                atomic_json(state_path, state)
                continue
            row_cursor = 0
            for batch in parquet.iter_batches(batch_size=args.batch_size, columns=["text"]):
                batch_start = row_cursor
                batch_end = batch_start + len(batch)
                row_cursor = batch_end
                if batch_end <= state["row_offset"]:
                    continue
                effective_start = max(batch_start, state["row_offset"])
                if effective_start > batch_start:
                    batch = batch.slice(effective_start - batch_start)
                texts = batch.column("text").to_pylist()
                encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
                chunks = []
                lengths = []
                consumed = 0
                batch_base_tokens = state["candidate_tokens"]
                for encoding in encodings:
                    if state["candidate_tokens"] >= target:
                        done = True
                        break
                    ids = encoding.ids
                    tokens = np.empty(len(ids) + 1, dtype="<u4")
                    tokens[:-1] = ids
                    tokens[-1] = args.eos_token_id
                    chunks.append(tokens)
                    lengths.append(len(tokens))
                    state["candidate_tokens"] += len(tokens)
                    state["candidate_documents"] += 1
                    consumed += 1
                state["row_offset"] = effective_start + consumed
                if chunks:
                    candidate_handle.write(np.concatenate(chunks).tobytes())
                    ends = np.cumsum(np.asarray(lengths, dtype="<u8")) + np.uint64(batch_base_tokens)
                    index_handle.write(ends.astype("<u8").tobytes())
                    relative = str(path.relative_to(args.input_root.resolve()))
                    if relative not in state["source_files"]:
                        state["source_files"].append(relative)
                candidate_handle.flush()
                index_handle.flush()
                os.fsync(candidate_handle.fileno())
                os.fsync(index_handle.fileno())
                atomic_json(state_path, state)
                now = time.monotonic()
                if now - last_log >= 60:
                    processed = state["candidate_tokens"] - initial_tokens
                    rate = processed / max(now - started, 1e-9)
                    print(
                        f"candidate={state['candidate_tokens']:,}/{target:,} "
                        f"documents={state['candidate_documents']:,} "
                        f"rate={rate:,.0f} tokens/s",
                        flush=True,
                    )
                    last_log = now
                if done:
                    break
                if row_cursor == parquet.metadata.num_rows:
                    state["file_index"] += 1
                    state["row_offset"] = 0
                    atomic_json(state_path, state)
                    break
        if not done:
            raise RuntimeError("FineWeb-Edu ended before the candidate target was reached")
        candidate_handle.flush()
        index_handle.flush()
        candidate_stats = verify_stream(
            candidate_path,
            state["candidate_tokens"],
            state["candidate_documents"],
            args.vocab_size,
            args.eos_token_id,
        )
        index = np.fromfile(index_path, dtype="<u8")
        if len(index) != state["candidate_documents"] + 1:
            raise ValueError("Candidate index length does not match document count")
        if index[0] != 0 or int(index[-1]) != state["candidate_tokens"]:
            raise ValueError("Candidate index boundaries do not match token count")
        if np.any(index[1:] <= index[:-1]):
            raise ValueError("Candidate document lengths must be positive")
        state["candidate"] = candidate_stats
        state["phase"] = "permutation"
        atomic_json(state_path, state)
    finally:
        candidate_handle.close()
        index_handle.close()


def create_permutation(args, state, state_path):
    permutation_path = args.output_dir.resolve() / "shuffle.npy"
    generator = np.random.Generator(np.random.PCG64(args.seed + 1))
    permutation = generator.permutation(state["candidate_documents"])
    temporary = permutation_path.with_suffix(".npy.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, permutation, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, permutation_path)
    state["permutation_sha256"] = sha256_file(permutation_path)
    state["permutation_algorithm"] = "numpy.random.Generator(PCG64(seed + 1)).permutation"
    state["numpy_version"] = np.__version__
    state["phase"] = "shuffle"
    atomic_json(state_path, state)


def write_shuffled_splits(args, state, state_path):
    output_dir = args.output_dir.resolve()
    train_handle = open_token_output(output_dir / "train.bin", state["train_tokens"])
    val_handle = open_token_output(output_dir / "val.bin", state["val_tokens"])
    candidate = np.memmap(
        output_dir / "candidate.bin",
        dtype="<u4",
        mode="r",
        shape=(state["candidate_tokens"],),
    )
    ends = np.fromfile(output_dir / "candidate.index", dtype="<u8")
    permutation_path = output_dir / "shuffle.npy"
    if sha256_file(permutation_path) != state["permutation_sha256"]:
        raise ValueError("Permutation file hash does not match prepare state")
    permutation = np.load(permutation_path, mmap_mode="r", allow_pickle=False)
    if len(permutation) != state["candidate_documents"]:
        raise ValueError("Permutation length does not match candidate document count")
    started = time.monotonic()
    last_log = started
    initial_documents = state["permutation_offset"]
    done = state["val_tokens"] >= args.val_tokens

    try:
        while state["permutation_offset"] < len(permutation) and not done:
            offset = state["permutation_offset"]
            document_ids = permutation[offset : offset + args.batch_size]
            chunks = {"train": [], "val": []}
            consumed = 0
            for document_id in document_ids:
                if state["val_tokens"] >= args.val_tokens:
                    done = True
                    break
                split = "train" if state["train_tokens"] < args.train_tokens else "val"
                start = int(ends[int(document_id)])
                end = int(ends[int(document_id) + 1])
                tokens = np.asarray(candidate[start:end], dtype="<u4")
                chunks[split].append(tokens)
                state[f"{split}_tokens"] += end - start
                state[f"{split}_documents"] += 1
                consumed += 1
            state["permutation_offset"] = offset + consumed
            for split, handle in (("train", train_handle), ("val", val_handle)):
                if chunks[split]:
                    handle.write(np.concatenate(chunks[split]).tobytes())
            train_handle.flush()
            val_handle.flush()
            os.fsync(train_handle.fileno())
            os.fsync(val_handle.fileno())
            atomic_json(state_path, state)
            now = time.monotonic()
            if now - last_log >= 60:
                processed = state["permutation_offset"] - initial_documents
                rate = processed / max(now - started, 1e-9)
                print(
                    f"shuffled_documents={state['permutation_offset']:,}/{len(permutation):,} "
                    f"train={state['train_tokens']:,}/{args.train_tokens:,} "
                    f"val={state['val_tokens']:,}/{args.val_tokens:,} "
                    f"rate={rate:,.0f} documents/s",
                    flush=True,
                )
                last_log = now
        if not done:
            raise RuntimeError("Candidate pool was exhausted before the validation target was reached")
        train_handle.flush()
        val_handle.flush()
        train_stats = verify_stream(
            output_dir / "train.bin",
            state["train_tokens"],
            state["train_documents"],
            args.vocab_size,
            args.eos_token_id,
        )
        val_stats = verify_stream(
            output_dir / "val.bin",
            state["val_tokens"],
            state["val_documents"],
            args.vocab_size,
            args.eos_token_id,
        )
        manifest = {
            "format": "little-endian uint32 tokens with EOS after every complete document",
            "tokenizer_path": str(args.tokenizer.resolve()),
            "tokenizer_sha256": state["tokenizer_sha256"],
            "vocab_size": args.vocab_size,
            "eos_token_id": args.eos_token_id,
            "encode_special_tokens_as_text": True,
            "seed": args.seed,
            "file_order": "SHA256(seed:relative_parquet_path)",
            "document_order": state["permutation_algorithm"],
            "numpy_version": state["numpy_version"],
            "permutation_sha256": state["permutation_sha256"],
            "candidate_target_tokens": args.train_tokens + args.val_tokens + args.candidate_margin_tokens,
            "candidate": state["candidate"],
            "candidate_source_files": state["source_files"],
            "used_permutation_documents": state["permutation_offset"],
            "train_target_tokens": args.train_tokens,
            "val_target_tokens": args.val_tokens,
            "train": train_stats,
            "val": val_stats,
        }
        meta = {
            "vocab_size": args.vocab_size,
            "tokenizer_key": "o200k-split-300k",
            "tokenizer_sha256": state["tokenizer_sha256"],
            "eos_token_id": args.eos_token_id,
            "train_tokens": state["train_tokens"],
            "val_tokens": state["val_tokens"],
            "shuffle_seed": args.seed,
            "permutation_sha256": state["permutation_sha256"],
        }
        atomic_pickle(output_dir / "meta.pkl", meta)
        atomic_json(output_dir / "manifest.json", manifest)
        atomic_json(
            output_dir / "verified.json",
            {
                "candidate_verified": True,
                "train_size_and_content_verified": True,
                "val_size_and_content_verified": True,
                "train_last_document_complete": True,
                "val_last_document_complete": True,
                "train": train_stats,
                "val": val_stats,
            },
        )
        state["complete"] = True
        state["phase"] = "complete"
        atomic_json(state_path, state)
        print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    finally:
        train_handle.close()
        val_handle.close()


def parse_args():
    workspace = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=workspace / "fineweb-edu/data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "tokenizers/o200k-split-300k/tokenizer.json",
    )
    parser.add_argument("--vocab-size", type=int, default=300_000)
    parser.add_argument("--train-tokens", type=int, default=10_071_048_192)
    parser.add_argument("--val-tokens", type=int, default=10_000_000)
    parser.add_argument("--candidate-margin-tokens", type=int, default=20_000_000)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--eos-token-id", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    input_root = args.input_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.tokenizer = args.tokenizer.resolve()
    sorted_files = sorted(input_root.glob("*/*.parquet"))
    if not sorted_files:
        raise ValueError(f"No Parquet files under {input_root}")
    layout = "\n".join(f"{path.relative_to(input_root)}:{path.stat().st_size}" for path in sorted_files)
    input_layout_sha256 = hashlib.sha256(layout.encode()).hexdigest()
    files = deterministic_file_order(sorted_files, input_root, args.seed)
    tokenizer_sha256 = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    expected = {
        "input_root": str(input_root),
        "input_layout_sha256": input_layout_sha256,
        "tokenizer_path": str(args.tokenizer),
        "tokenizer_sha256": tokenizer_sha256,
        "vocab_size": args.vocab_size,
        "eos_token_id": args.eos_token_id,
        "train_target_tokens": args.train_tokens,
        "val_target_tokens": args.val_tokens,
        "candidate_margin_tokens": args.candidate_margin_tokens,
        "seed": args.seed,
        "batch_size": args.batch_size,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock_handle = (args.output_dir / ".prepare.lock").open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"Another preparer holds {args.output_dir / '.prepare.lock'}") from exc

    state_path = args.output_dir / "prepare_state.json"
    try:
        if state_path.is_file():
            state = json.loads(state_path.read_text())
            for key, value in expected.items():
                if state.get(key) != value:
                    raise ValueError(f"State mismatch for {key}: {state.get(key)!r} != {value!r}")
            if state.get("complete"):
                print(json.dumps(state, indent=2, ensure_ascii=False), flush=True)
                return
        else:
            for name in (
                "candidate.bin",
                "candidate.index",
                "shuffle.npy",
                "train.bin",
                "val.bin",
                "meta.pkl",
                "manifest.json",
                "verified.json",
            ):
                path = args.output_dir / name
                if path.exists():
                    raise FileExistsError(f"Refusing to overwrite unregistered output: {path}")
            state = {
                **expected,
                "version": 2,
                "phase": "collect",
                "file_index": 0,
                "row_offset": 0,
                "candidate_tokens": 0,
                "candidate_documents": 0,
                "source_files": [],
                "permutation_offset": 0,
                "train_tokens": 0,
                "val_tokens": 0,
                "train_documents": 0,
                "val_documents": 0,
                "complete": False,
            }
            atomic_json(state_path, state)

        if state["phase"] == "collect":
            tokenizer = Tokenizer.from_file(str(args.tokenizer))
            tokenizer.encode_special_tokens = True
            collect_candidates(args, files, tokenizer, state, state_path)
        if state["phase"] == "permutation":
            create_permutation(args, state, state_path)
        if state["phase"] == "shuffle":
            write_shuffled_splits(args, state, state_path)
    finally:
        lock_handle.close()


if __name__ == "__main__":
    main()
