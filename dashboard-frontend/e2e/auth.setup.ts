import { expect, test as setup } from "@playwright/test";

import { ADMIN_PASSWORD, login } from "./helpers";

setup("sign in as admin", async ({ page }) => {
  await login(page, "admin", ADMIN_PASSWORD);
  await expect(page).toHaveURL(/\/$/);
  await page.context().storageState({ path: "e2e/.auth/admin.json" });
});
