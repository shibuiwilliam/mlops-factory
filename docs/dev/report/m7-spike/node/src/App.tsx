import { useState } from "react";
import type { components } from "./api";
type Health = components["schemas"]["Health"];
export function App() {
  const [h] = useState<Health>({ status: "ok", version: "0" });
  return <main><h1>probe</h1><p data-testid="status">{h.status}</p></main>;
}
