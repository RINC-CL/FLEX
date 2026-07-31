from __future__ import annotations

from method.custom.same.integration import SameIntegration, ensure_peft_extension_registered
from method.factory import CLMethodFactory


@CLMethodFactory.register("same_hcsoinn")
class Same_hcsoinnIntegration(SameIntegration):
    """SAME LoRA experts routed by HC-SOINN topology classifiers."""

    pass
