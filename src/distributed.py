import os
import torch
import torch.distributed as dist


def init_distributed():
    """
    Initialize torch.distributed if launched by torchrun.
    Returns: (distributed: bool, local_rank: int)
    """
    if "RANK" not in os.environ:
        return False, 0

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return True, local_rank
