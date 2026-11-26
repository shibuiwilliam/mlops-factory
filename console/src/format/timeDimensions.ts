/**
 * The dimensions of a read-API `Row` whose value is a time. The backend writes them with one shape
 * (`vocab.TIME`: `yyyy-mm-ddThh:mm:ss[.f]Z` or with `+hh:mm`) under these names (`vocab._TIMES`);
 * tests/unit/test_y12_formatting.py compares this list with the backend's, so a new time dimension cannot be
 * added there and forgotten here. A dimension is also shown as a time when its VALUE has that shape, whatever
 * its name.
 */
export const TIME_DIMENSIONS: readonly string[] = [
  "created_at",
  "updated_at",
  "heartbeat_at",
  "ended_at",
  "started_at",
  "stopped_at",
  "registered_at",
  "issued_at",
  "expires_at",
  "revoked_at",
  "used_at",
  "written_at",
  "recorded_at",
  "last_changed_at",
  "watermark",
  "window_end",
];

/** An ISO 8601 date-time with a zone, the shape the backend gives every time (and the one a screen must not show raw). */
export const ISO_TIME_SHAPE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/;

export function isTimeDimension(name: string, value: string): boolean {
  return TIME_DIMENSIONS.includes(name) || ISO_TIME_SHAPE.test(value);
}
