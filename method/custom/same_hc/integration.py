from __future__ import annotations

from method.custom.same.integration import SameIntegration, ensure_peft_extension_registered
from method.factory import CLMethodFactory


@CLMethodFactory.register("same_hc")
class Same_hcIntegration(SameIntegration):
    """SAME with clustered routing prototypes enabled by config."""

    pass
