import importlib
from typing import Any

__all__ = [
    "Environment",
    "DiscoverConfig",
    "discover",
    "State",
    "BaseRewardEvaluator",
    "SandboxRewardEvaluator",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DiscoverConfig": ("ttt_discover.discovery", "DiscoverConfig"),
    "discover": ("ttt_discover.discovery", "discover"),
    "Environment": ("ttt_discover.tinker_utils.dataset_builder", "Environment"),
    "State": ("ttt_discover.tinker_utils.state", "State"),
    "BaseRewardEvaluator": ("ttt_discover.environments.base_reward_evaluator", "BaseRewardEvaluator"),
    "SandboxRewardEvaluator": ("ttt_discover.environments.sandbox_reward_evaluator", "SandboxRewardEvaluator"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

