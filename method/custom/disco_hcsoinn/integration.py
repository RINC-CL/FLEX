from __future__ import annotations

from method.custom.disco.integration import DiscoIntegration, ensure_peft_extension_registered
from method.factory import CLMethodFactory


@CLMethodFactory.register("disco_hcsoinn")
class Disco_hcsoinnIntegration(DiscoIntegration):
    """DISCO LoRA experts routed by HC-SOINN topology classifiers."""

    pass
