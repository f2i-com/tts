// Draws the picture shown when the site is shared, and the phone icon, from the built page:
//   npm run demo, then in another window: node tools/site_share.cjs [address]
// Needs Playwright. Set PLAYWRIGHT to its folder if it isn't installed here.
const { chromium } = require(process.env.PLAYWRIGHT || "playwright");
const fs = require("node:fs");
const path = require("node:path");
const img = path.resolve(__dirname, "..", "site", "public", "img");
const address = process.argv[2] || "http://localhost:8080/dist/";
const style = `.sh-nav, .sh-companion, #heroForm, .intro p, .caption, .names, .band, main, .site-foot { display: none !important }
  .wrap { width: 1100px !important } .sh-bar { padding: 34px 0 0 !important } .sh-name { font-size: 34px !important }
  .intro { display: block !important; padding: 20px 0 0 !important }
  h1 { font-size: 62px !important; max-width: none !important; white-space: nowrap }
  header.field { height: 630px; position: relative }
  .photo-wrap { position: absolute !important; left: 0; right: 0; bottom: 0 } .photo { --w: 1130px !important }
  .person.picked { filter: none !important } .person.picked::before { display: none !important }`;
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
  await page.route("**/app.js*", (route) => route.abort());
  await page.goto(address);
  await page.addStyleTag({ content: style });
  await page.evaluate(() => { for (const i of document.querySelectorAll(".person img")) i.sizes = "600px"; });
  await page.waitForTimeout(1500);
  await page.screenshot({ path: path.join(img, "share.jpg"), type: "jpeg", quality: 88 });
  const icon = await browser.newPage({ viewport: { width: 180, height: 180 } });
  const svg = fs.readFileSync(path.join(img, "icon.svg"), "utf8").replace("<svg", "<svg width=180 height=180").replace('rx="8"', 'rx="0"');
  await icon.setContent(`<style>*{margin:0}svg{display:block}</style>${svg}`);
  await icon.screenshot({ path: path.join(img, "icon-180.png") });
  await browser.close();
})();
