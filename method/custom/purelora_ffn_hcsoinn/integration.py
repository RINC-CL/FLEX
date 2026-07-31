from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_ffn_hcsoinn")
class Purelora_ffn_hcsoinnIntegration(PureloraIntegration):
    """PureLoRA FFN-only expert pool routed by HC-SOINN."""

    pass


PureloraFfnHcsoinnIntegration = Purelora_ffn_hcsoinnIntegration
