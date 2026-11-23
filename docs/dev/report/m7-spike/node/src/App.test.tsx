import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { App } from "./App";
it("renders status", () => {
  render(<App />);
  expect(screen.getByTestId("status").textContent).toBe("ok");
});
