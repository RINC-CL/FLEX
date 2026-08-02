from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_ffn_ranpac")
class Purelora_ffn_ranpacIntegration(PureloraIntegration):
    """PureLoRA FFN-only expert pool routed by RanPAC classifiers."""

    pass


PureloraFfnRanpacIntegration = Purelora_ffn_ranpacIntegration
