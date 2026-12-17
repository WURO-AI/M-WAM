"""Encode every LIBERO-Plus instruction (including language perturbations) into a text cache."""
import argparse

import torch

from mwam.data.text import TextEncoder, normalize_instruction

ap = argparse.ArgumentParser()
ap.add_argument("--gemma", required=True)
ap.add_argument("--base-cache", default=None, help="existing cache to extend (optional)")
ap.add_argument("--out", required=True)
args = ap.parse_args()
from libero.libero import benchmark  # noqa: E402  (LIBERO-Plus on PYTHONPATH)

table = torch.load(args.base_cache) if args.base_cache else {}
instr = set()
for s in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]:
    suite = benchmark.get_benchmark_dict()[s]()
    instr |= {normalize_instruction(suite.get_task(i).language) for i in range(suite.n_tasks)}
missing = sorted(instr - set(table))
print(f"{len(instr)} instructions, {len(missing)} new")
enc = TextEncoder(args.gemma)
for i in range(0, len(missing), 32):
    for s, f in zip(missing[i:i + 32], enc(missing[i:i + 32]).cpu()):
        table[s] = f
torch.save(table, args.out)
print("saved", len(table))
