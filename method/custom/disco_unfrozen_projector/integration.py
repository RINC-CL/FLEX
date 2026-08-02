from method.custom.disco.integration import (
    DiscoIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("disco_unfrozen_projector")
class Disco_unfrozen_projectorIntegration(DiscoIntegration):
    """Native DISCO inference for checkpoints trained with an unfrozen projector."""

    pass
