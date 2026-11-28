"""Per-profile limits of Quick modeling (design 18 sections 5.3.1 and 7.4).

The profile decides the size limits (file, rows, columns, memory, storage), the time limits
(`max_request_minutes`, `max_trial_minutes` which is soft) and the thread count. It does NOT decide
the number of trials: `--trials` is a fixed 1..200 range for every profile (`max_trials_per_request`
belongs to the six cases and is not applied here).
"""

from __future__ import annotations

from dataclasses import dataclass

from mlops_factory.paths import FactoryPaths, dir_size_bytes
from mlops_factory.profiles import GIB, PROFILES, Profile
from mlops_factory.quick.errors import QuickError, Reason

MIB = 1024**2
TRIALS_MIN, TRIALS_MAX, TRIALS_DEFAULT = 1, 200, 20
MINUTES_MIN, MINUTES_DEFAULT = 1, 10
MIN_ROWS = 50
WARN_ROWS = 200
BYTES_PER_CELL = 8
MEMORY_COPIES = 4  # the estimate counts rows x columns x 8 bytes x 4 copies in flight
INTAKE_MEMORY_FRACTION = 0.5  # of rss_target_gib
EXPANDED_MATRIX_FRACTION = 0.35  # of rss_target_gib (after features, design 18 section 5.7)
CSV_CHUNK_ROWS = 100_000

# (max file bytes, max rows, max columns): design 18 section 5.3.1
_SIZE_LIMITS: dict[str, tuple[int, int, int]] = {
    "lite": (100 * MIB, 500_000, 300),
    "standard": (500 * MIB, 2_000_000, 500),
    "extended": (1024 * MIB, 5_000_000, 1_000),
}


@dataclass(frozen=True)
class Limits:
    profile: str
    max_file_bytes: int
    max_rows: int
    max_columns: int
    rss_target_gib: float
    cpu_threads: int
    max_trial_minutes: int
    max_request_minutes: int
    storage_cap_gib: int
    min_rows: int = MIN_ROWS
    warn_rows: int = WARN_ROWS

    @property
    def intake_memory_budget_bytes(self) -> int:
        return int(self.rss_target_gib * GIB * INTAKE_MEMORY_FRACTION)

    @property
    def expanded_matrix_budget_bytes(self) -> int:
        return int(self.rss_target_gib * GIB * EXPANDED_MATRIX_FRACTION)

    @property
    def storage_cap_bytes(self) -> int:
        return self.storage_cap_gib * GIB

    @property
    def memory_cell_cap(self) -> int:
        """The cell count the intake memory rule allows (rows x used columns)."""
        return self.intake_memory_budget_bytes // (BYTES_PER_CELL * MEMORY_COPIES)

    def estimated_intake_bytes(self, rows: int, used_columns: int) -> int:
        return rows * used_columns * BYTES_PER_CELL * MEMORY_COPIES

    def check_intake_memory(self, rows: int, used_columns: int) -> None:
        """rows x used columns x 8 x 4 must not exceed half of `rss_target_gib` (the stricter rule wins)."""
        est = self.estimated_intake_bytes(rows, used_columns)
        if est > self.intake_memory_budget_bytes:
            raise QuickError(
                Reason.too_large_for_profile,
                limit="estimated_memory",
                estimated_mib=est // MIB,
                budget_mib=self.intake_memory_budget_bytes // MIB,
                profile=self.profile,
            )

    def estimated_expanded_bytes(self, train_rows: int, n_features: int) -> int:
        return train_rows * n_features * BYTES_PER_CELL

    def check_expanded_matrix(self, train_rows: int, n_features: int) -> None:
        """After features: train rows x features x 8 bytes must not exceed 35% of `rss_target_gib`."""
        est = self.estimated_expanded_bytes(train_rows, n_features)
        if est > self.expanded_matrix_budget_bytes:
            raise QuickError(
                Reason.too_large_for_profile,
                limit="expanded_matrix",
                estimated_mib=est // MIB,
                budget_mib=self.expanded_matrix_budget_bytes // MIB,
                profile=self.profile,
            )

    def check_storage(
        self, paths: FactoryPaths, estimate_bytes: int, *, used_bytes: int | None = None
    ) -> None:
        """Before any copy: the size of `.factory` plus the estimate must fit `storage_cap_gib`.

        `used_bytes` lets a caller (or a test) pass the measured size; by default it is measured with
        `paths.dir_size_bytes` (regular files below `.factory`, symlinks not followed).
        """
        used = dir_size_bytes(paths.factory) if used_bytes is None else used_bytes
        if used + estimate_bytes > self.storage_cap_bytes:
            raise QuickError(
                Reason.storage_cap_reached,
                used_mib=used // MIB,
                estimate_mib=estimate_bytes // MIB,
                cap_gib=self.storage_cap_gib,
                profile=self.profile,
            )


def limits_for(profile: str | Profile) -> Limits:
    """The limits of a profile (an unknown name is a usage error, exit 64)."""
    prof = profile if isinstance(profile, Profile) else PROFILES.get(str(profile))
    if prof is None or prof.name not in _SIZE_LIMITS:
        raise QuickError(Reason.invalid_argument, field="profile")
    file_bytes, rows, columns = _SIZE_LIMITS[prof.name]
    return Limits(
        profile=prof.name,
        max_file_bytes=file_bytes,
        max_rows=rows,
        max_columns=columns,
        rss_target_gib=prof.rss_target_gib,
        cpu_threads=prof.cpu_threads,
        max_trial_minutes=prof.max_trial_minutes,
        max_request_minutes=prof.max_request_minutes,
        storage_cap_gib=prof.storage_cap_gib,
    )


MAX_MINUTES_ANY_PROFILE = max(p.max_request_minutes for p in PROFILES.values())
