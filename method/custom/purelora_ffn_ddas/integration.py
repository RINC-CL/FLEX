from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_ffn_ddas")
class Purelora_ffn_ddasIntegration(PureloraIntegration):
    """PureLoRA FFN-only expert pool routed by DDAS."""

    pass


PureloraFfnDdasIntegration = Purelora_ffn_ddasIntegration
