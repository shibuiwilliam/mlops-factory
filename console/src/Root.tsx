import { QueryClientProvider, type QueryClient } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { HashRouter } from "react-router";
import { App } from "./App";
import type { ApiClient } from "./api/client";
import { ApiProvider } from "./api/context";
import { I18nProvider } from "./i18n/I18nProvider";
import { PollingProvider, type PollingConfig } from "./api/polling";

/**
 * Providers around `App`. Routes use the URL hash (`#/models`): the console is served as static files,
 * so a deep link needs no server-side fallback and the router can never shadow a path under `/api`. The language
 * (`I18nProvider`) is inside the router: it lives in the query of the address, like the Project and the Model.
 */
export function Root({
  api,
  queryClient,
  router,
  polling,
}: {
  api: ApiClient;
  queryClient: QueryClient;
  router?: ReactNode;
  /** Poll intervals (tests give short ones); the application uses the defaults of `api/polling.tsx`. */
  polling?: PollingConfig;
}) {
  const tree = router ?? (
    <HashRouter>
      <I18nProvider>
        <App />
      </I18nProvider>
    </HashRouter>
  );
  return (
    <ApiProvider value={api}>
      <QueryClientProvider client={queryClient}>
        {polling === undefined ? tree : <PollingProvider value={polling}>{tree}</PollingProvider>}
      </QueryClientProvider>
    </ApiProvider>
  );
}
