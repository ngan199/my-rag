"""
Determinism: seed every random number generator the pipeline touches, so a rerun
picks the same corpus slice, the same eval questions and the same model init (Step 0).
"""
import os
import random

import numpy as np
import torch


def set_determinism(seed: int) -> None:
    """Seed every RNG we touch so runs are reproducible."""
    random.seed(seed)                       # Python's random (question sampling, shuffles)
    np.random.seed(seed)                    # NumPy (clustering, synthetic vectors)
    os.environ["PYTHONHASHSEED"] = str(seed)    # inherited by subprocesses
    torch.manual_seed(seed)                 # PyTorch on CPU
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)         # PyTorch on the Apple GPU
    # The generator (Ollama) is made deterministic per request by temperature=0 (greedy decoding).
