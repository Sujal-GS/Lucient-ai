import { chromium } from "playwright"

const consoleErrors = []
const failedRequests = []

const browser = await chromium.launch()
const page = await browser.newPage()

page.on("console", (msg) => {
  if (msg.type() === "error") consoleErrors.push(msg.text())
})
page.on("requestfailed", (req) => {
  failedRequests.push(`${req.method()} ${req.url()} -- ${req.failure()?.errorText}`)
})
page.on("response", (res) => {
  if (res.url().includes("/api/") && res.status() >= 400) {
    failedRequests.push(`${res.status()} ${res.url()}`)
  }
})

console.log("Navigating to /analyze...")
await page.goto("http://localhost:3000/analyze", { waitUntil: "networkidle" })
await page.waitForSelector("text=Upload media file")
await page.screenshot({ path: "scratch_e2e_1_idle.png" })
console.log("Idle state screenshot taken.")

const fileInput = page.locator('input[type="file"]')
await fileInput.setInputFiles("C:\\CORE\\Hack\\scratch\\sample_100.jpg")
console.log("File selected, waiting for analysis to start...")

await page.waitForSelector("text=Running forensic analysis", { timeout: 15000 }).catch(() => {
  console.log("(processing state may have been too fast to catch)")
})
await page.screenshot({ path: "scratch_e2e_2_processing.png" })

console.log("Waiting for completion (up to 60s)...")
await page.waitForSelector("text=Forensic Assessment", { timeout: 60000 })
await page.screenshot({ path: "scratch_e2e_3_complete.png", fullPage: true })
console.log("Complete state screenshot taken.")

const caseId = await page.locator("text=Case ID:").locator("..").innerText()
const sha = await page.locator("text=SHA-256:").locator("..").innerText()
const bodyText = await page.locator("body").innerText()

console.log("\n--- Extracted result info ---")
console.log(caseId.replace(/\s+/g, " "))
console.log(sha.replace(/\s+/g, " ").slice(0, 120))
console.log("\nContains mock case id 'CAS-2026-9824X'?", bodyText.includes("CAS-2026-9824X"))
console.log("Contains real case id prefix 'LUC-2026'?", bodyText.includes("LUC-2026"))
console.log("Contains hardcoded '91%'?", bodyText.includes("91%"))

console.log("\n--- Console errors ---")
console.log(consoleErrors.length ? consoleErrors.join("\n") : "(none)")
console.log("\n--- Failed/error requests ---")
console.log(failedRequests.length ? failedRequests.join("\n") : "(none)")

await browser.close()
