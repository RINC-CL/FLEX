from __future__ import annotations

from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_hcsoinn")
class Purelora_hcsoinnIntegration(PureloraIntegration):
    """PureLoRA expert pool routed by HC-SOINN topology classifiers."""

    pass


PureloraHcsoinnIntegration = Purelora_hcsoinnIntegration
