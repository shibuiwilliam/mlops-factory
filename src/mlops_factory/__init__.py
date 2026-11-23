"""MLOps Factory."""

from mlops_factory import _psutil_compat

__version__ = "0.1.0"

# psutil 7.2.2 on macOS can raise SystemError for an unreadable process; make it AccessDenied so
# every process scan's `except psutil.Error` holds (H02-R2, `_psutil_compat`).
_psutil_compat.install()
