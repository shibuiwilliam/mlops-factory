"""Errors of the plugin host (design 19 §4, P09).

`PluginRefused`: the host decided not to load, run or accept something (the manifest, the allow-list, the
distribution, an input or an output); nothing of the plugin was executed when it is raised before a run.
`PluginFailed`: an admitted plugin ran and did not finish well (time limit, nonzero exit, too much disk).
Messages name the rule and the file or field, never the content of a data file.
"""

from __future__ import annotations

from typing import Literal

RefusalCode = Literal[
    "manifest_missing",
    "manifest_invalid",
    "manifest_too_large",
    "forbidden_format",
    "api_version_unsupported",
    "network_required",
    "env_not_allowed",
    "not_allowed",
    "digest_mismatch",
    "id_mismatch",
    "distribution_invalid",
    "entry_invalid",
    "allow_list_invalid",
    "input_refused",
    "output_refused",
    "stage_not_allowed",
    "work_dir_not_empty",
    "location_invalid",
]
FailureCode = Literal["timeout", "exit_nonzero", "disk_limit"]


class PluginError(Exception):
    """Base of the plugin host errors; `code` is a closed vocabulary."""

    code: str

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class PluginRefused(PluginError):
    """The host refused (fail closed)."""

    def __init__(self, code: RefusalCode, detail: str) -> None:
        super().__init__(code, detail)


class PluginFailed(PluginError):
    """An admitted plugin ran and failed."""

    def __init__(self, code: FailureCode, detail: str) -> None:
        super().__init__(code, detail)
