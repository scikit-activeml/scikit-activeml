"""
The :mod:`skactiveml.classifier` module.
"""

from ._mixture_model_classifier import MixtureModelClassifier
from ._parzen_window_classifier import ParzenWindowClassifier
from ._wrapper import SklearnClassifier, SlidingWindowClassifier

__all__ = [
    "multiannotator",
    "ParzenWindowClassifier",
    "MixtureModelClassifier",
    "SklearnClassifier",
    "SlidingWindowClassifier",
]

try:
    from ._wrapper import SkorchClassifier  # noqa: F401

    __all__ += ["SkorchClassifier"]
except ImportError:  # pragma: no cover
    pass

try:
    from ._wrapper import RiverClassifier  # noqa: F401

    __all__ += ["RiverClassifier"]
except ImportError:  # pragma: no cover
    pass

try:
    from ._wrapper import CapyMOAClassifier  # noqa: F401

    __all__ += ["CapyMOAClassifier"]
except ImportError:  # pragma: no cover
    pass

# Imported last, because it imports `SkorchClassifier` from this package.
from . import multiannotator
