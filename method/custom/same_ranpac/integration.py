from __future__ import annotations

from method.custom.same.integration import SameIntegration, ensure_peft_extension_registered
from method.factory import CLMethodFactory


@CLMethodFactory.register("same_ranpac")
class Same_ranpacIntegration(SameIntegration):
    """SAME LoRA experts routed by dual-modality RanPAC classifiers."""

    pass
