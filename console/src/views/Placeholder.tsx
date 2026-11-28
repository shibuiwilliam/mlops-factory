import { useT } from "../i18n";

/** A navigation target whose view belongs to a later task. It says so; it shows no data and no zero. */
export function Placeholder({ title, task }: { title: string; task: string }) {
  const t = useT();
  return (
    <section aria-labelledby="placeholder-title">
      <h2 id="placeholder-title">{title}</h2>
      <p className="notice notice-info" data-testid="placeholder">
        {t("views.placeholder.not_implemented", { task })}
      </p>
    </section>
  );
}
