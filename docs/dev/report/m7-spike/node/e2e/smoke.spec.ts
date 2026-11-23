import { test, expect } from "@playwright/test";
test("loads built page", async ({ page }) => {
  await page.goto("http://127.0.0.1:4173/");
  await expect(page.getByTestId("status")).toHaveText("ok");
});
