/**
 * Who the console's operations run as (`GET /api/me`, ADR-0073 decision 9). There is no login: the answer does not
 * depend on the browser, only on what the console resolved when it started. It is read again on an interval (the
 * registry of actors can change under a running console, and the console then refuses: `subject_changed`), so the
 * warning bar and the controls follow what the console would do now.
 */
import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import { ME_KEY } from "../queryClient";
import type { Me } from "./client";
import { useApi } from "./context";
import type { ApiError } from "./errors";
import { usePollingConfig } from "./polling";

export function useMe(): UseQueryResult<Me, ApiError | Error> {
  const api = useApi();
  const { defaultMs } = usePollingConfig();
  return useQuery<Me, ApiError | Error>({
    queryKey: ME_KEY,
    queryFn: () => api.me(),
    refetchInterval: defaultMs,
    refetchIntervalInBackground: false,
    staleTime: 0,
  });
}
