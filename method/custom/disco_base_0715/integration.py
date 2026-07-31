from method.custom.disco.integration import DiscoIntegration, ensure_peft_extension_registered
from method.factory import CLMethodFactory


@CLMethodFactory.register("disco_base_0715")
class DiscoBase0715Integration(DiscoIntegration):
    pass


# core/load_model.py historically resolves aliases with
# f"{method_name.capitalize()}Integration".
Disco_base_0715Integration = DiscoBase0715Integration
