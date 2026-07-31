from method.custom.hide_llava.integration import (
    Hide_llavaIntegration,
    ensure_peft_extension_registered,
)
from method.factory import CLMethodFactory


@CLMethodFactory.register("hide_llava_hcsoinn")
class Hide_llava_hcsoinnIntegration(Hide_llavaIntegration):
    """HiDe-LLaVA experts selected by dual-modality HC-SOINN hard routing."""

    pass
