import { Component, type ReactNode } from "react";

interface State {
  readonly failed: boolean;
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
    return (
      <div role="alert" className="notice notice-error" data-view-failed="true">
        <strong>This screen failed to render.</strong>
        <p>
          The rest of the console is unaffected: the bar above still says who operations run as, and the other screens
          work. Choose another view, or reload this page to try this one again.
        </p>
      </div>
    );
  }
}
