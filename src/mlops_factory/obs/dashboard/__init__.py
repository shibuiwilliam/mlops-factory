"""Product and factory observability (O01, docs/dev/adr/0057-observability-dashboard.md).

Read-only: a consistent copy of the control ledger (`snapshot`), the prediction exports and the
stored documents are aggregated with DuckDB (`collect`), one prediction is correlated to its lineage
(`trace`), and the result is written as a static HTML page (`render`) and a JSON/CSV export
(`export`). Every displayed value carries its state (measured, or why it is not) and the sources it
was computed from (`model`). `cli.dashboard_app` is the Typer app (mounted as `dashboard`).
"""
