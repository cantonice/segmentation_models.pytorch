import warnings

from . import train
from . import losses
from . import metrics
from . import hooks
from . import optimizer
from . import config
from . import logger

__all__ = ["train", "losses", "metrics", "hooks", "optimizer", "config", "logger"]

warnings.warn(
    "`smp.utils` module is deprecated and will be removed in future releases.",
    DeprecationWarning,
)
