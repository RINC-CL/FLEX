"""FS500 experiment alias: same integration + config from ``config/methods/same_fs500.py``."""

from method.custom.same.integration import SameIntegration as Same_fs500Integration
from method.custom.same.integration import ensure_peft_extension_registered

__all__ = ["Same_fs500Integration", "ensure_peft_extension_registered"]
