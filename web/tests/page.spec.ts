import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const range = (page: Page) => page.locator("#audited").innerText();

async function open(page: Page): Promise<void> {
  await page.goto("/");
  await expect(page.locator("#trace button")).toHaveCount(10);
}

test("checking strips by mouse changes the range", async ({ page }) => {
  await open(page);
  await page.locator("#trace button").nth(2).click();
  await expect(page.locator("#trace button").nth(2)).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("#trace button").nth(2)).toContainText("PVC");
  await page.getByRole("button", { name: "Submit strip" }).click();
  const first = await range(page);
  expect(first).toMatch(/% to .*%/);
  // One strip of each group starts the range, and the next ones narrow it.
  for (let i = 0; i < 3; i++) await page.getByRole("button", { name: "Submit strip" }).click();
  await expect(page.locator("#checked")).toHaveText("4");
  expect(await range(page)).not.toBe(first);
});

test("checking strips by keyboard works without touching the mouse", async ({ page }) => {
  await open(page);
  await page.keyboard.press("3");
  await page.keyboard.press("0");
  await expect(page.locator('#trace button[aria-pressed="true"]')).toHaveCount(2);
  await page.keyboard.press("3");
  await expect(page.locator('#trace button[aria-pressed="true"]')).toHaveCount(1);
  await page.keyboard.press("Enter");
  await expect(page.locator("#checked")).toHaveText("1");
  await expect(page.locator("#feedback")).toContainText("you 1");
  // Tab reaches a beat, and Space marks it.
  await page.locator("#trace button").first().focus();
  await page.keyboard.press("Space");
  await expect(page.locator("#trace button").first()).toHaveAttribute("aria-pressed", "true");
});

test("the range narrows with the reference labels, up to the last strip", async ({ page }) => {
  await open(page);
  const width = async () => {
    const [low, high] = (await range(page)).split(" to ").map(parseFloat);
    return high! - low!;
  };
  const skip = page.getByRole("button", { name: /reference labels for 25/ });
  await skip.click();
  await expect(page.locator("#checked")).toHaveText("25");
  const early = await width();
  for (let i = 0; i < 15; i++) await skip.click();
  await expect(page.locator("#checked")).toHaveText("400");
  expect(await width()).toBeLessThan(early / 2);
  await expect(skip).toBeDisabled();
  await expect(page.locator("#strip-title")).toHaveText("All strips are checked");
});

test("every recording gives a range that holds its reference burden after 400 strips", async ({ page }) => {
  await open(page);
  for (const choice of await page.getByRole("radio").all()) {
    await choice.check();
    await expect(page.locator("#checked")).toHaveText("0");
    for (let i = 0; i < 16; i++) await page.locator("#skip").click();
    await page.locator("#reveal").click();
    await expect(page.locator("#truth")).toContainText("inside your range");
  }
});

for (const [name, width, height, scheme] of [
  ["phone", 375, 812, "light"],
  ["desktop", 1440, 1000, "light"],
  ["dark", 1440, 1000, "dark"],
] as const) {
  test(`no serious accessibility problem and no sideways scroll: ${name}`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await page.emulateMedia({ colorScheme: scheme });
    const problems: string[] = [];
    page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
    await open(page);
    await page.getByRole("radio").nth(2).check();
    await page.locator("#skip").click();
    await page.locator("#skip").click();
    await page.keyboard.press("4");
    await page.locator("#reveal").click();
    await page.screenshot({ path: `test-results/${name}.png`, fullPage: true });
    const found = await new AxeBuilder({ page }).analyze();
    const serious = found.violations.filter((one) => ["serious", "critical"].includes(one.impact ?? ""));
    expect(serious.map((one) => `${one.id}: ${one.nodes[0]?.html}`)).toEqual([]);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    expect(problems).toEqual([]);
  });
}
