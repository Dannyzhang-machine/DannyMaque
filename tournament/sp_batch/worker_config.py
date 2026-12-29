"""Select logical GPU workers within the current CUDA allocation."""
import os


def fleet_options(default="0", threads=4):
    text = os.environ.get("SPB_GPUS", default)
    if text == "auto":
        import torch
        gpus = list(range(torch.cuda.device_count()))
    else:
        try:
            gpus = [int(item) for item in text.split(",")]
        except ValueError as exc:
            raise ValueError("SPB_GPUS must be auto or a list of logical CUDA IDs") from exc
    if not gpus or min(gpus) < 0 or len(set(gpus)) != len(gpus):
        raise ValueError("Expected distinct non-negative logical GPU indices")
    threads = int(os.environ.get("SPB_THREADS", threads))
    if threads < 1:
        raise ValueError("SPB_THREADS must be positive")
    # Inherit CPU allocation from the scheduler rather than pinning to a host-specific core list.
    return dict(gpus=gpus, threads=threads, groups=None)
