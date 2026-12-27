const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
(async () => {
  const browser = await chromium.launch({
    ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {}),
    headless: true,
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    page.on("pageerror", (error) => console.log("Browser error:", error.message));
    await page.goto("http://127.0.0.1:3088", { timeout: 90000 });

    await page
      .getByRole("button", { name: "View recipe", exact: true })
      .waitFor({ timeout: 60000 });
    await page.getByRole("button", { name: "Browse recipes", exact: true }).click();
    await page.getByRole("heading", { name: "Browse recipes", exact: true }).waitFor();
    await page
      .getByRole("textbox", { name: "Describe a recipe craving" })
      .fill("Something with greens");
    await page.getByRole("button", { name: /Find recipes/ }).click();
    await page.getByRole("heading", { name: /Results for/ }).waitFor();
    await page.getByRole("article").getByRole("button").first().click();
    await page.getByRole("button", { name: "Missing ingredients", exact: true }).click();
    await page.getByRole("checkbox", { name: "onions", exact: true }).check();
    await page.getByRole("button", { name: "Review changes", exact: true }).click();
    await page.getByRole("button", { name: "Keep original", exact: true }).click();
    await page.getByRole("button", { name: "Missing ingredients", exact: true }).click();
    await page.getByRole("checkbox", { name: "onions", exact: true }).check();
    await page.getByRole("button", { name: "Review changes", exact: true }).click();
    await page.getByRole("button", { name: "Approve", exact: true }).click();
    if (await page.getByRole("heading", { name: "Ask CookMate" }).count())
      throw Error("Chat appears before cooking.");
    await page.getByRole("button", { name: /Choose this recipe/ }).click();
    const servingsName = page.getByRole("spinbutton");
    if ((await servingsName.getAttribute("id")) === "none") throw Error("Unexpected input");
    const base = page.getByLabel("Starting servings", { exact: true });
    if (await base.count()) {
      await base.fill("2");
      await page.getByRole("button", { name: "Confirm", exact: true }).click();
    }
    await page.getByLabel(/^Servings/).fill("2");
    await page.getByRole("button", { name: "Confirm", exact: true }).click();
    await page.getByRole("checkbox").first().waitFor();
    for (const box of await page.getByRole("checkbox").all()) await box.check();
    await page.getByRole("button", { name: /Confirm checklist/ }).click();
    await page.getByRole("button", { name: /Start cooking/ }).click();
    const chat = page.getByRole("heading", { name: "Ask CookMate" });
    await chat.waitFor();
    const card = await page.getByRole("progressbar").boundingBox();
    if ((await chat.boundingBox()).x <= card.x + card.width)
      throw Error("Chat is not on the right.");
    const timerButton = page.getByRole("button", { name: "Timer", exact: true });
    if (await timerButton.count()) await timerButton.click();
    else {
      await page.getByLabel("Timer (seconds)", { exact: true }).fill("1");
      await page.getByRole("button", { name: "Confirm", exact: true }).click();
    }
    await page
      .getByRole("textbox", { name: "Message CookMate" })
      .fill("How should I do this step?");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await page
      .getByRole("log")
      .getByText(/Follow the current instruction/)
      .waitFor();
    await page.waitForTimeout(1200);
    await page.reload();
    await page.getByText(/Time’s up!/).waitFor();
    await page.getByRole("button", { name: "Pause", exact: true }).click();
    await page.getByRole("heading", { name: "Cooking paused" }).waitFor();
    await page.reload();
    await page.getByRole("heading", { name: "Cooking paused" }).waitFor();
    await page.getByRole("button", { name: "Resume cooking" }).click();
    await page.getByRole("button", { name: "Done", exact: true }).click();
    await page.setViewportSize({ width: 390, height: 840 });
    await chat.waitFor();
    const mobile = await page.getByRole("progressbar").boundingBox();
    if ((await chat.boundingBox()).y <= mobile.y) throw Error("Chat does not stack on mobile.");
    await page.getByRole("button", { name: /Exit to kitchen/ }).click();
    await page.getByRole("heading", { name: "What shall we cook today?" }).waitFor();
    if (await chat.count()) throw Error("Chat still appears on homepage");
    await page.getByRole("button", { name: "Resume session" }).click();
    await chat.waitFor();
    await page.setViewportSize({ width: 1280, height: 900 });
    for (let i = 0; i < 30; i++) {
      const done = page.getByRole("button", { name: "Done", exact: true });
      if (!(await done.count())) break;
      await Promise.all([
        page.waitForResponse(
          (response) =>
            response.url().endsWith("/events") && response.request().method() === "POST",
        ),
        done.click(),
      ]);
      await page.getByRole("status").filter({ hasText: "Working" }).waitFor({ state: "hidden" });
    }
    await page.getByRole("heading", { name: "You made it!" }).waitFor();
    await page.getByLabel("Comments (optional)").fill("Good result");
    await page.getByRole("button", { name: "Rate 4 out of 5" }).click();
    await page.getByText("Your rating: 4/5", { exact: true }).waitFor();
    await page.getByRole("button", { name: "Save this version", exact: true }).click();
    await page.getByRole("button", { name: "Saved recipes", exact: true }).click();
    await page.getByRole("main").getByRole("article").getByRole("button").first().click();
    await page.getByRole("button", { name: /Choose this recipe/ }).waitFor();
    await page.getByRole("button", { name: "Cooking history", exact: true }).click();
    await page.getByText("4/5", { exact: false }).waitFor();
    await page.getByRole("button", { name: "Cook again", exact: true }).click();
    await page.getByRole("button", { name: /Choose this recipe/ }).waitFor();
    console.log(
      "Browser passed: discovery, preparation, chat, timer, pause, reload, mobile, resume, completion, rating and saved version",
    );
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
