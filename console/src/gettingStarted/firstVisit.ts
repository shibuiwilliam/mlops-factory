/**
 * The one thing the console keeps in the browser: that the first-visit banner of the Getting Started page was closed
 * (Y19, ADR-0073 decision 8). It is a convenience, never state the console relies on:
 *  - what is stored is the constant "1" under one key: no credential, no selection, no value of the API, no id;
 *  - a read or a write that fails (storage blocked, full, or not there: the browser may throw on the mere access) is
 *    caught, and the banner then simply shows again on the next visit;
 *  - the Project and Model are NOT stored here: the address holds them (Y15).
 * The same constants are named by the tests, so a second key or a different value is a failing test.
 */
export const DISMISSED_KEY = "mlops-factory.getting-started.dismissed";
export const DISMISSED_VALUE = "1";

/** True only when storage is readable and holds the mark; any failure reads as "not closed yet". */
export function readDismissed(): boolean {
  try {
    // eslint-disable-next-line no-restricted-syntax -- the one use of browser storage: a constant closed-banner mark, never a token or a value (see the module comment)
    return window.localStorage.getItem(DISMISSED_KEY) === DISMISSED_VALUE;
  } catch {
    return false;
  }
}

/** Remember that the banner was closed; a failure is ignored (the banner closes for this visit and may return later). */
export function rememberDismissed(): void {
  try {
    // eslint-disable-next-line no-restricted-syntax -- the one use of browser storage: a constant closed-banner mark, never a token or a value (see the module comment)
    window.localStorage.setItem(DISMISSED_KEY, DISMISSED_VALUE);
  } catch {
    // storage is a convenience: nothing else depends on this write
  }
}
