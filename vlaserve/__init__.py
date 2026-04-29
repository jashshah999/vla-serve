__version__ = "0.1.0"

from .models.base import VLAModel
from .models.registry import load_model

# These will be implemented in their respective modules.
# Import stubs so the top-level exports are available.
def __getattr__(name):
    if name == "VLAServer":
        from .serving import VLAServer
        return VLAServer
    if name == "AsyncControlLoop":
        from .control import AsyncControlLoop
        return AsyncControlLoop
    if name == "export_model":
        from .export import export_model
        return export_model
    raise AttributeError(f"module 'vlaserve' has no attribute {name!r}")

__all__ = [
    "__version__",
    "VLAModel",
    "VLAServer",
    "AsyncControlLoop",
    "load_model",
    "export_model",
]
