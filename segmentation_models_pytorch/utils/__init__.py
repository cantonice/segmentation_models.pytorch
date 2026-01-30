import warnings

from . import train
from . import losses
from . import metrics
from . import hooks
from . import optimizer
from . import config

__all__ = ["train", "losses", "metrics", "hooks", "optimizer", "config"]

warnings.warn(
    "`smp.utils` module is deprecated and will be removed in future releases.",
    DeprecationWarning,
)
