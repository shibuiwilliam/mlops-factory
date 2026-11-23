"""Resource profiles (docs/design/02-mac-runtime.md). Stdlib-only.

Values are the initial design values. B02 records the first measurements in
docs/dev/adr/0003-dependency-lock-and-spike.md; changes require a new ADR.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

GIB = 1024**3


@dataclass(frozen=True)
class Profile:
    name: str
    min_ram_gib: int
    rss_target_gib: float
    cpu_threads: int
    max_concurrent_training: int
    max_trial_minutes: int
    max_trials_per_request: int
    max_request_minutes: int
    storage_cap_gib: int
    os_reserve_disk_gib: int = 5
    setup_recommended_free_gib: int = 15

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def thread_env(self) -> dict[str, str]:
        """Thread caps (and the active profile name) passed to every child job (numpy/BLAS/torch)."""
        n = str(self.cpu_threads)
        return {
            "OMP_NUM_THREADS": n,
            "OPENBLAS_NUM_THREADS": n,
            "MKL_NUM_THREADS": n,
            "VECLIB_MAXIMUM_THREADS": n,
            "NUMEXPR_NUM_THREADS": n,
            "TOKENIZERS_PARALLELISM": "false",
            # the active profile's name: the inference backends bound their threads by the ACTIVE profile
            # (backends/matrix_backend.py), so a serving slot started without a live supervisor still knows it
            "FACTORY_PROFILE": self.name,
        }


PROFILES: dict[str, Profile] = {
    "lite": Profile("lite", 8, 2.0, 2, 1, 10, 3, 30, 3),
    "standard": Profile("standard", 16, 6.0, 4, 1, 30, 8, 120, 10),
    "extended": Profile("extended", 32, 10.0, 4, 1, 60, 12, 240, 20),
}


@dataclass(frozen=True)
class RssVerdict:
    """Whether the measured Factory RSS fits a profile's target (J01-S4). Never a silent pass."""

    profile: str
    fits: bool
    total_bytes: int
    target_bytes: int
    components: dict[str, int]

    @property
    def headroom_bytes(self) -> int:
        return self.target_bytes - self.total_bytes

    def reason(self) -> str:
        mib = 1024**2
        parts = ", ".join(f"{k}={v / mib:.0f} MiB" for k, v in sorted(self.components.items()))
        verdict = "within" if self.fits else "EXCEEDS"
        return (
            f"measured Factory RSS {self.total_bytes / mib:.0f} MiB ({parts}) {verdict} the {self.profile} "
            f"profile target of {self.target_bytes / mib:.0f} MiB"
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "profile": self.profile,
            "fits": self.fits,
            "total_bytes": self.total_bytes,
            "target_bytes": self.target_bytes,
            "headroom_bytes": self.headroom_bytes,
            "components": dict(sorted(self.components.items())),
            "reason": self.reason(),
        }


def temporal_rss_fits(profile: Profile, measured_rss: Mapping[str, int]) -> RssVerdict:
    """Count the Temporal server and worker (and any other measured Factory process) toward the
    profile's Factory RSS target (docs/design/02-mac-runtime.md, J01).

    `measured_rss` maps a component name (e.g. `temporal_server`, `temporal_worker`, `api`) to its
    measured resident set size in bytes. The caller measures; this function never assumes a value, and
    an empty or negative measurement is refused rather than counted as zero (an unmeasured component is
    not a component that fits). It reports `fits=False` when the sum is above the target; callers must
    then report and stop (never continue silently).

    Context only (docs/dev/report/m7-spike.md, 2026-11-20, one 128 GiB Mac, not a constant of this
    function): the dev server was about 120 MiB idle and 220 MiB loaded, a worker about 140 MiB.
    """
    if not measured_rss:
        raise ValueError("no RSS was measured; an unmeasured component cannot be reported as fitting")
    bad = {k: v for k, v in measured_rss.items() if not isinstance(v, int) or isinstance(v, bool) or v < 0}
    if bad:
        raise ValueError(f"RSS must be a non-negative number of bytes: {sorted(bad)}")
    total = sum(measured_rss.values())
    target = int(profile.rss_target_gib * GIB)
    return RssVerdict(
        profile=profile.name,
        fits=total <= target,
        total_bytes=total,
        target_bytes=target,
        components=dict(measured_rss),
    )


def get_profile(name: str) -> Profile:
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {sorted(PROFILES)}") from None
