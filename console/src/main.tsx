import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createApiClient } from "./api/client";
import { createQueryClient } from "./queryClient";
import { Root } from "./Root";
import "./styles.css";

const container = document.getElementById("root");
if (container === null) throw new Error("index.html has no #root");
createRoot(container).render(
  <StrictMode>
    <Root api={createApiClient()} queryClient={createQueryClient()} />
  </StrictMode>,
);
