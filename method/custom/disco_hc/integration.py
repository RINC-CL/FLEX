from __future__ import annotations

from method.custom.disco.integration import DiscoIntegration, ensure_peft_extension_registered
from method.factory import CLMethodFactory


@CLMethodFactory.register("disco_hc")
class Disco_hcIntegration(DiscoIntegration):
    """DISCO with clustered text routing prototypes enabled by config."""

    pass
