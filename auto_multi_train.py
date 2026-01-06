import argparse
import os
import subprocess
import sys
from typing import List, Dict, Tuple

import torch


DEFAULT_SEED_MAP: Dict[str, int] = {
    "densenet": 11,
    "convnext": 22,
    "efficientnet": 33,
    "alexnet": 44,
    "cnn_fastkan": 55,
}


def chunk(lst: List[str], n: int) -> List[List[str]]:
    return [lst[i:i + n] for i in range(0, len(lst), n)]


def split_gpus_evenly(gpu_ids: List[int], n_models: int, max_gpus_per_model: int) -> List[List[int]]:
    """
    Split GPUs evenly across models.
    Requires len(gpu_ids) >= n_models. Otherwise use batching.
    Caps per-model GPU allocation by max_gpus_per_model.
    """
    g = len(gpu_ids)
    if g < n_models:
        raise ValueError("split_gpus_evenly requires gpus >= models. Use batching instead.")

    base = max(1, g // n_models)
    rem = g % n_models

    alloc = []
    idx = 0
    for i in range(n_models):
        k = base + (1 if i < rem else 0)
        k = min(k, max_gpus_per_model)
        if idx + k > g:
            k = max(1, g - idx)
        alloc.append(gpu_ids[idx: idx + k])
        idx += k

    return alloc


def run(cmd: List[str], env: dict) -> subprocess.Popen:
    print("RUN:", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, env=env)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="e.g. densenet convnext efficientnet alexnet cnn_fastkan",
    )
    p.add_argument("--max-gpus-per-model", type=int, default=2)
    p.add_argument(
        "--gpu-list",
        type=str,
        default="",
        help="Optional restrict GPUs, e.g. '0,1,2,3'. If empty, use all visible GPUs.",
    )
    p.add_argument(
        "--bootstrap",
        action="store_true",
        help="Enable bootstrap (WITH replacement) for each model.",
    )
    p.add_argument(
        "--seed-map",
        type=str,
        default="",
        help="Optional override seed map: 'convnext=101,efficientnet=202'",
    )

    # forward other args to train.py via evalute.py (e.g. --freeze-backbone --epochs 50 ...)
    args, extra = p.parse_known_args()

    # Decide GPU list
    if args.gpu_list.strip():
        gpu_ids = [int(x.strip()) for x in args.gpu_list.split(",") if x.strip() != ""]
    else:
        gpu_ids = list(range(torch.cuda.device_count()))

    if len(gpu_ids) == 0:
        raise SystemExit("No CUDA GPUs detected.")

    models = [m.lower() for m in args.models]
    max_gpus_per_model = max(1, args.max_gpus_per_model)

    # Build seed map
    seed_map = dict(DEFAULT_SEED_MAP)
    if args.seed_map.strip():
        # format: a=1,b=2
        for part in args.seed_map.split(","):
            part = part.strip()
            if not part:
                continue
            k, v = part.split("=")
            seed_map[k.strip().lower()] = int(v.strip())

    def build_cmd(model: str, gpus_for_model: List[int]) -> Tuple[List[str], dict]:
        """
        Build command and env for a single model training process.
        - Restrict GPU visibility by CUDA_VISIBLE_DEVICES
        - Use DDP (torchrun) if allocated >1 GPU
        - If bootstrap is enabled: append --mode bootstrap --bootstrap-seed <seed>
        """
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus_for_model))

        # default: single process
        cmd = [sys.executable, "evalute.py", "--model", model] + extra

        if args.bootstrap:
            seed = seed_map.get(model, 0)
            cmd += ["--mode", "bootstrap", "--bootstrap-seed", str(seed)]

        # DDP if allocated >1 GPU
        if len(gpus_for_model) > 1:
            cmd = [
                "torchrun",
                f"--nproc_per_node={len(gpus_for_model)}",
                "evalute.py",
                "--model",
                model,
            ] + extra

            if args.bootstrap:
                seed = seed_map.get(model, 0)
                cmd += ["--mode", "bootstrap", "--bootstrap-seed", str(seed)]

        return cmd, env

    # Strategy:
    # - If GPUs >= models: run concurrently, split GPUs evenly
    # - Else: run in batches with 1 GPU/model
    if len(gpu_ids) >= len(models):
        alloc = split_gpus_evenly(gpu_ids, len(models), max_gpus_per_model)
        procs = []
        for m, g in zip(models, alloc):
            print(f"[INFO] Model={m} | GPUs={g} | Bootstrap={args.bootstrap}", flush=True)
            cmd, env = build_cmd(m, g)
            procs.append(run(cmd, env))

        codes = [p.wait() for p in procs]
        raise SystemExit(max(codes))

    else:
        batches = chunk(models, len(gpu_ids))
        exit_code = 0

        for bi, batch_models in enumerate(batches, start=1):
            print(
                f"\n=== BATCH {bi}/{len(batches)}: {batch_models} on GPUs {gpu_ids} | Bootstrap={args.bootstrap} ===\n",
                flush=True,
            )

            procs = []
            for m, gpu in zip(batch_models, gpu_ids):
                print(f"[INFO] Model={m} | GPUs={[gpu]} | Bootstrap={args.bootstrap}", flush=True)
                cmd, env = build_cmd(m, [gpu])
                procs.append(run(cmd, env))

            codes = [p.wait() for p in procs]
            exit_code = max(exit_code, max(codes))

        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
