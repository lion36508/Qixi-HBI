"""Set TorchTPU launch environment, then delegate CLI parsing to torchrun."""
from __future__ import annotations

import torch
from torch.distributed.run import main as torchrun_main


def main() -> None:
    if not hasattr(torch, "tpu") or not hasattr(torch.tpu, "distributed"):
        raise RuntimeError(
            "TorchTPU is not installed. Install torch_tpu in a provisioned TPU VM."
        )
    set_launch_env = getattr(torch.tpu.distributed, "set_tpu_launch_env", None)
    if not callable(set_launch_env):
        raise RuntimeError(
            "This torch_tpu version does not expose set_tpu_launch_env(); "
            "update torch_tpu to a supported version before launching."
        )
    set_launch_env()
    torchrun_main()


if __name__ == "__main__":
    main()
