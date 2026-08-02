from method.custom.purelora.integration import (
    PureloraIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("purelora_proof")
class Purelora_proofIntegration(PureloraIntegration):
    """PureLoRA experts routed by PROOF stage-1 module."""

    pass


PureloraProofIntegration = Purelora_proofIntegration
