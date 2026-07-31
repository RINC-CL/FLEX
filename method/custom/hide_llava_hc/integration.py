from __future__ import annotations

from method.custom.hide_llava.integration import (
    Hide_llavaIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("hide_llava_hc", "hide_hc")
class Hide_llava_hcIntegration(Hide_llavaIntegration):
    """HiDeLLaVA with clustered routing prototypes enabled by config."""

    pass
