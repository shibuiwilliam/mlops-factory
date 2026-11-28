import { Component, type ReactNode } from "react";
import { useT } from "../i18n/I18nProvider";

interface State {
  readonly failed: boolean;
}

/** What a failed view says, in the language of the address (a class component cannot call a hook: this is its function child). */
function ViewFailed() {
  const t = useT();
  return (
    <div role="alert" className="notice notice-error" data-view-failed="true">
      <strong>{t("shell.view_failed.title")}</strong>
      <p>{t("shell.view_failed.body")}</p>
    </div>
  );
}

/**
 * Keeps a view that throws from taking the whole page with it. The layout (the operations bar, the kill switch, the
 * navigation) stays; only the view says it failed to render. It has nothing of the error to show (an error message
 * can hold anything the view was rendering), so it says so and offers a way back: another view works, and so does
 * this one after a reload. Nothing is logged. Placed with `key` = the route, so moving to another view clears it.
 */
export class ViewBoundary extends Component<{ children: ReactNode }, State> {
  override state: State = { failed: false };

  static getDerivedStateFromError(): State {
    return { failed: true };
  }

  override render(): ReactNode {
    if (!this.state.failed) return this.props.children;
    return <ViewFailed />;
  }
}
