"""Bits per byte of one checkpoint on the fixed RQ4.1 held-out windows, saved per window.

Run inside a Slurm GPU allocation (started by rq41/suite_job.py):
  python -m rq41.bpb --run RUN --step STEP --out NEW_DIR

Windows: the first 400 windows (the playbook's 50 batches of 8) of the run's validation shards
(data.val_dir; /scratch/gw1b-class/data/fineweb-edu-10B/val for every Team 3 run), read by index in
order. Each window has seq_len+1 tokens; the 2048 next-token targets are scored with the model's own
loss function. Bytes are the UTF-8 length of each target piece (the SentencePiece word marker counts
as a space, byte-fallback pieces count 1, control and unknown pieces count 0).
bpb = sum(nats) / (ln 2 * sum(bytes)). Per-window records allow paired bootstrap comparisons.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

N_WINDOWS = 400
WORD_MARKER = "▁"


def piece_bytes(sp):
    """UTF-8 byte count of every vocabulary id, as an array indexed by id."""
    table = np.zeros(sp.get_piece_size(), dtype=np.int64)
    for i in range(len(table)):
        if sp.is_control(i) or sp.is_unknown(i):
            table[i] = 0
        elif sp.is_byte(i):
            table[i] = 1
        else:
            table[i] = len(sp.id_to_piece(i).replace(WORD_MARKER, " ").encode("utf-8"))
    return table


def bits_per_byte(nats, n_bytes):
    return float(np.sum(nats) / (math.log(2) * np.sum(n_bytes)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", required=True, type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", help="token-shard folder; default is the run's data.val_dir")
    args = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        ap.error("run inside a Slurm allocation (rq41/suite.sbatch)")

    import jax.numpy as jnp
    from flax import nnx
    from gw1b.data import TokenDataset
    from gw1b.evaluate import load_run
    from gw1b.rq41_evaluation import build_metadata
    from gw1b.rq41_records import canonical, file_sha256, reserve_output, write_json
    from gw1b.tokenizer import Tokenizer

    out = reserve_output(args.out)
    model, cfg, loaded = load_run(args.run, args.step, shard_params=False)
    if loaded != args.step:
        raise ValueError("restored step {} differs from requested {}".format(loaded, args.step))
    tok = Tokenizer(cfg.data.tokenizer)
    data_dir = args.data or cfg.data.val_dir
    dataset = TokenDataset(data_dir, cfg.data.seq_len)
    if dataset.n_windows < N_WINDOWS:
        raise ValueError("{} has only {} windows".format(data_dir, dataset.n_windows))
    table = piece_bytes(tok.sp)

    @nnx.jit
    def window_loss(model, inputs, targets):
        return model.loss(inputs, targets)  # mean over the window's targets, as in gw1b.evaluate

    start = time.time()
    rows = []
    for index in range(N_WINDOWS):
        window = dataset.window(index)
        inputs, targets = window[:-1][None, :], window[1:][None, :]
        mean = float(window_loss(model, jnp.asarray(inputs), jnp.asarray(targets)))
        n_bytes = int(table[targets[0]].sum())
        rows.append({"window": index, "tokens": int(targets.shape[1]), "nats": mean * targets.shape[1],
                     "bytes": n_bytes, "tokens_sha256": hashlib.sha256(window.tobytes()).hexdigest()})
    seconds = time.time() - start
    nats = np.array([r["nats"] for r in rows])
    n_bytes = np.array([r["bytes"] for r in rows])
    with (out / "records.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")
    metadata = build_metadata(args.run, cfg, model, tok, loaded, 1, 0)
    summary = {"bpb": bits_per_byte(nats, n_bytes), "mean_loss_nats_per_token": float(nats.sum() / (N_WINDOWS * cfg.data.seq_len)),
               "windows": N_WINDOWS, "tokens": int(N_WINDOWS * cfg.data.seq_len), "bytes": int(n_bytes.sum()),
               "data_dir": str(data_dir), "data_files": dataset.files[:3],
               "windows_sha256": hashlib.sha256("".join(r["tokens_sha256"] for r in rows).encode()).hexdigest(),
               "byte_rule": "utf-8 bytes of each target piece; word marker = space; byte pieces 1; control/unknown 0",
               "seconds": seconds, "source_sha256": file_sha256(Path(__file__))}
    write_json(out / "summary.json", {**summary, "model": metadata["model"], "provenance": metadata["provenance"],
                                     "protocol": metadata["protocol"]})
    print(json.dumps(summary, indent=2), flush=True)
    print("[rq41.bpb] wrote {}".format(out), flush=True)


if __name__ == "__main__":
    main()
