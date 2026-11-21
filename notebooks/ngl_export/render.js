const fs = require("fs");
const path = require("path");
const puppeteer = require("puppeteer-core");

// Paths default to this directory. CHROME, JOBS and OUT can be overridden in the
// environment; NGL's UMD build must sit beside page.html as ngl.js.
const CHROME =
  process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const JOBS = process.env.JOBS || path.join(__dirname, "jobs.json");
const OUT = process.env.OUT || path.join(__dirname, "out");
const PAGE = "file://" + path.join(__dirname, "page.html");

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const jobs = JSON.parse(fs.readFileSync(JOBS, "utf8"));
  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: "new",
    args: [
      "--allow-file-access-from-files",
      "--enable-unsafe-swiftshader",
      "--use-angle=swiftshader",
      "--hide-scrollbars",
      "--no-sandbox",
      "--window-size=1100,1100",
    ],
  });
  const page = await browser.newPage();
  await page.setViewport({ width: 1100, height: 1100, deviceScaleFactor: 1 });
  page.on("console", (m) => console.log("  [page]", m.text()));
  page.on("pageerror", (e) => console.log("  [error]", e.message));
  await page.goto(PAGE, { waitUntil: "load" });
  await page.waitForFunction("window.ready === true", { timeout: 30000 });
  const webgl = await page.evaluate(() => {
    const c = document.createElement("canvas");
    const gl = c.getContext("webgl2") || c.getContext("webgl");
    return gl ? gl.getParameter(gl.VERSION) + " | " + gl.getParameter(gl.RENDERER) : "NONE";
  });
  console.log("WebGL:", webgl);

  for (const job of jobs) {
    const dataUrl = await page.evaluate((j) => window.renderStructure(j), job);
    const base64 = dataUrl.split(",")[1];
    const file = path.join(OUT, job.id + ".png");
    fs.writeFileSync(file, Buffer.from(base64, "base64"));
    console.log(`${job.id}  ${(fs.statSync(file).size / 1024).toFixed(0)} KB`);
  }
  await browser.close();
})().catch((e) => { console.error('FAILED', e.message); process.exit(1); });
