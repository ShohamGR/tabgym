"""TRL-backed post-training adapters."""

from icllm.training.records import GRPORecord, RenderedTrainingExample, SFTRecord
from icllm.training.rewards import answer_reward, format_reward

__all__ = [
    "GRPORecord", "RenderedTrainingExample", "SFTRecord", "TRLTrainerFactory",
    "answer_reward", "format_reward",
]


def __getattr__(name: str):
    # TRLTrainerFactory imports torch. On Cluster, that import takes about 65 s, and the
    # evaluation helpers that read a config through this package do not need torch.
    if name == "TRLTrainerFactory":
        from icllm.training.trl_trainers import TRLTrainerFactory
        return TRLTrainerFactory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
