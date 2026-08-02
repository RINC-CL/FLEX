from method.custom.disco.integration import (
    DiscoIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("disco_frozen_projector")
class Disco_frozen_projectorIntegration(DiscoIntegration):
    """DISCO experts trained without updating the MM Projector."""

    pass
