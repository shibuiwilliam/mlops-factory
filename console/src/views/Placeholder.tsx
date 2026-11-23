/** A navigation target whose view belongs to a later task. It says so; it shows no data and no zero. */
export function Placeholder({ title, task }: { title: string; task: string }) {
  return (
    <section aria-labelledby="placeholder-title">
      <h2 id="placeholder-title">{title}</h2>
      <p className="notice notice-info" data-testid="placeholder">
        Not implemented yet: this view is planned in task {task}.
      </p>
    </section>
  );
}
