from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_ffn_hc")
class Purelora_ffn_hcIntegration(PureloraIntegration):
    """PureLoRA FFN-only expert pool with HC prototypes."""

    pass


PureloraFfnHcIntegration = Purelora_ffn_hcIntegration
