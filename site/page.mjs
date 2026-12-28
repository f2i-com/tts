import { PEOPLE } from "./people.mjs";
import { ANCHOR, bar, demo } from "../speech-demo/markup.js";

const url = "https://tts.computer/";
const title = "TTS: text to speech with thirteen voices, in your browser";
const description = "Turn writing into speech, dialogue and song in your browser. Thirteen natural English voices share one model under 5 MB, each with a talking face, and your words stay on your device.";
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const nameOf = (id) => id[0].toUpperCase() + id.slice(1);

const mark = '<svg class="mark" viewBox="0 0 44 20" aria-hidden="true"><path d="M1 17c4 0 5-14 10-14s4 14 8 14 5-14 10-14 4 14 8 14 3-5 6-5"/></svg>';

// Deep voices are set wide and heavy, high voices narrow and light.
const pitchType = (hz) => {
  const p = Math.log2(hz / 74) / Math.log2(229 / 74);
  return `--wd:${Math.round(125 - 47 * p)};--wt:${Math.round(860 - 400 * p)}`;
};

const people = (faces) => PEOPLE.map((p, i) => `
        <div class="person${p.id === "ryan" ? " picked" : ""}" data-who="${p.id}"><img src="${faces}${p.id}.webp" srcset="${faces}${p.id}-s.webp 260w, ${faces}${p.id}.webp 520w" sizes="(max-width: 760px) 30vw, (max-width: 1340px) 18vw, 236px" width="520" height="605" alt=""${i > 6 ? ' fetchpriority="high"' : ""} decoding="async"></div>`).join("");

const names = (faces) => PEOPLE.map((p) => `
        <li><button type="button" data-who="${p.id}" aria-pressed="${p.id === "ryan"}" style="${pitchType(p.hz)}"><img src="${faces}${p.id}-face.webp" alt="" width="96" height="96" loading="lazy" decoding="async"><span>${nameOf(p.id)}</span> <small>${p.kind}</small></button></li>`).join("");

const mb = (bytes) => (bytes < 1e5 ? `${Math.round(bytes / 1000)} KB` : `${(bytes / 1e6).toFixed(1)} MB`);

const SCRIPTS = [
  {
    id: "exLines", mode: "script", title: "Give every line a speaker",
    text: "Start a line with a name in square brackets. Add how it should be said, and the voice follows. You can also set the speed, the pitch and the pauses.",
    button: "Perform it",
    code: `[ryan, hesitant] So, I might have brought someone home.
[serena, curious] Who's hiding behind your coat?
[kit, surprised] Is that a puppy?
[ivy, delighted] Oh, look at those ears!`,
  },
  {
    id: "exSounds", mode: "script", title: "Add the sounds people make",
    text: "TTS has 53 sounds that aren’t words, from a sigh to a sneeze. Each voice makes them in its own way, and the face acts them out.",
    button: "Perform it",
    code: `[pippa, cheerful] You'll never guess what happened at the meeting. [giggle]
[rowan, calm] [hmm] Go on.
[pippa] The projector fell off the table, [gasp] and everyone just carried on talking! [laugh]`,
  },
  {
    id: "exSong", mode: "sing", title: "Write a tune",
    text: "Give each note a length in beats, then the words. TTS splits the words into syllables and sings them. The studio has a piano for picking out notes, and choirs of several parts.",
    button: "Sing it",
    code: `[bpm=108 lyrics="Twinkle twinkle little star how I wonder what you are"]
C4:1 C4:1 G4:1 G4:1 | A4:1 A4:1 G4:2 | F4:1 F4:1 E4:1 E4:1 | D4:1 D4:1 C4:2`,
  },
];
const tint = (code) => esc(code).replace(/\[[^\]]*\]/g, (t) => `<b>${t}</b>`);

const CODE = `import init, { TTS, encodeWav } from "./tts.js";

await init();
const voice = new TTS("female");
const model = await fetch("./overlays/neural.ttsn");
voice.loadOverlay(await model.arrayBuffer());

const speech = await voice.speakAsync("The lake is quiet.");
const wav = encodeWav(speech.samples, speech.sampleRate);

speech.words;    // when each word starts and ends
speech.visemes;  // the mouth, 200 times a second`;

function take(html, from, to, name) {
  const a = html.indexOf(from);
  const b = html.indexOf(to, a);
  if (a < 0 || b < 0) throw new Error(`The release's index.html has no ${name}`);
  return html.slice(a, b + to.length);
}

function studio(controls, faces) {
  const main = take(controls, '<section class="section composer"', "</main>", "composer").replace("</main>", "")
    .replace(/<canvas id="tractCanvas"[^>]*><\/canvas>\s*<span class="plate-id" id="activeSpeakerBadge" hidden><\/span>/, `<div class="face-stage" id="faceStage">
            <span class="plate-id" id="activeSpeakerBadge" hidden></span>
            <div class="seg seg-sm" id="faceStyle" role="group" aria-label="How the character is drawn">
              <button type="button" value="3d" class="active" aria-pressed="true" title="Drag the character to turn them around">3D</button>
              <button type="button" value="2d" aria-pressed="false">2D</button>
            </div>
            <div class="cast-row" id="castRow" aria-hidden="true"></div>
            <img class="stand-in" src="${faces}ryan.webp" alt="" width="520" height="605" loading="lazy">
          </div>
          <canvas id="tractCanvas" width="460" height="340"></canvas>`)
    .replace('<div class="plate stage-plate">', '<div class="plate stage-plate" data-view="split">');
  if (!main.includes('id="faceStage"')) throw new Error("The release's stage has changed");
  const side = take(controls, '<aside class="surface col-side">', "</aside>", "side panel");
  // A labelled group needs a role for screen readers to announce its name.
  const named = (html) => html.replace(/<div (?![^>]*role=)([^>]*aria-label=)/g, '<div role="group" $1');
  return { main: named(main), side: named(side) };
}

// Addresses are relative, so the site works in any folder. Only 404.html, which a host serves for
// any address at all, has to know where the site starts.
const head = ({ stamp, title, robots = "", base = "./" }) => `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="theme-color" content="#b1123f">
<title>${title}</title>${robots}
<link rel="icon" href="${base}img/icon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="${base}img/icon-180.png">
<link rel="preload" href="${base}fonts/mona-sans.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="${base}${stamp("styles.css")}">`;

const foot = `
<footer class="site-foot">
  <div class="wrap">
    <p>© 2026 Website Live Pty Ltd</p>
    <ul>
      <li><a href="https://f2i.com/">f2i.com</a></li>
      <li><a href="https://stt.computer/">Speech to text</a></li>
      <li><a href="https://bot.computer/">Talking characters</a></li>
      <li><a href="https://github.com/f2i-com/tts">Source on GitHub</a></li>
    </ul>
  </div>
</footer>`;

/**
 * `stamp(file)` gives a file's address with its version, `size(file)` its { bytes, compressed }, and
 * `shared` is the folder with this build's copy of speech-demo/.
 */
export function page({ stamp, size, controls, shared, modules }) {
  const faces = `./${shared}people/`;
  const { main, side } = studio(controls, faces);
  const share = `${url}${stamp("img/share.jpg")}`;
  const data = {
    "@context": "https://schema.org", "@type": "WebApplication", name: "TTS", url, description,
    applicationCategory: "MultimediaApplication", operatingSystem: "Any", browserRequirements: "Requires WebAssembly SIMD", inLanguage: "en",
    isAccessibleForFree: true, license: "https://www.apache.org/licenses/LICENSE-2.0", offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
    image: share, sameAs: "https://github.com/f2i-com/tts",
    publisher: { "@type": "Organization", name: "Website Live Pty Ltd", url: "https://f2i.com/" },
  };
  return `${head({ stamp, title })}
<meta name="description" content="${description}">
<link rel="canonical" href="${url}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="TTS">
<meta property="og:url" content="${url}">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${description}">
<meta property="og:image" content="${share}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="A group photo of the thirteen TTS voices">
<meta name="twitter:card" content="summary_large_image">
<script type="application/ld+json">${JSON.stringify(data)}</script>
${modules.map((m) => `<link rel="modulepreload" href="./${m}">`).join("\n")}
<script src="./offline.js"></script>
</head>
<body>
<a class="skip" href="#studio">Skip to the studio</a>
<header class="field">
  <div class="wrap">
    ${bar({
      name: "TTS", mark, home: "./", companion: { name: "STT", label: "Speech to text", href: "https://stt.computer/" },
      links: [["Studio", "#studio"], ["Speech-to-speech", `#${ANCHOR}`], ["Scripts", "#scripts"], ["Use it", "#use"], ["Questions", "#questions"], ["GitHub", "https://github.com/f2i-com/tts"]],
    })}

    <div class="intro">
      <div>
        <h1>Text to speech with a whole cast</h1>
        <p>TTS turns your writing into speech, dialogue and song inside your browser. These thirteen voices share one model of under 5 MB, and what you type stays on your device.</p>
      </div>
      <form id="heroForm" autocomplete="off">
        <label for="heroText">What should they say?</label>
        <textarea id="heroText" rows="2" maxlength="600" placeholder="Leave this empty and they’ll introduce themselves"></textarea>
        <div class="actions">
          <button class="gold" id="hearBtn" type="submit">Hear Ryan</button>
          <button class="ghost" id="sceneBtn" type="button">Take the group photo</button>
          <a class="ghost" href="#${ANCHOR}">Try speech-to-speech</a>
        </div>
      </form>
    </div>
  </div>

  <div class="photo-wrap">
    <div class="photo" id="photo">${people(faces)}
    </div>
    <p class="caption" id="caption">Pick anyone to hear them</p>
    <p class="sr-only" id="heroStatus" role="status"></p>
    <p class="sr-only" id="chosen" role="status"></p>
  </div>
  <div class="band">
    <ul class="names" id="names" aria-label="Voices">${names(faces)}
    </ul>
  </div>
</header>

<main>
<section class="studio" id="studio" aria-labelledby="studioTitle">
  <div class="wrap">
    <div class="studio-top">
      <div>
        <h2 id="studioTitle">Voice studio</h2>
        <p>Write, choose a voice, and shape it. You can watch the face and see inside the vocal tract as it speaks.</p>
        <p><a href="#${ANCHOR}">Try speech-to-speech</a> to say the words instead of typing them.</p>
      </div>
      <div class="device">
        <span class="local-indicator" id="deviceBadge" role="status">Local CPU</span>
        <span class="perf" id="perfBadge" title="Output format and how fast the last utterance rendered">24 kHz mono</span>
      </div>
    </div>
    <div class="studio-grid">
      <div class="surface col-main">
      ${main}
      </div>
      ${side}
    </div>
    <div id="studioPanel"></div>
  </div>
</section>

<section class="speech" id="${ANCHOR}" aria-labelledby="speechToSpeechTitle">
  <div class="wrap">
    <div class="sd">${demo({ people: faces })}
    </div>
  </div>
</section>

<section class="scripts" id="scripts" aria-labelledby="scriptsTitle">
  <div class="wrap">
    <h2 id="scriptsTitle">Write it like a script</h2>${SCRIPTS.map((s) => `
    <article>
      <div>
        <h3>${s.title}</h3>
        <p>${s.text}</p>
        <button type="button" data-script="${s.id}" data-mode="${s.mode}">${s.button}</button>
      </div>
      <pre id="${s.id}" tabindex="0" aria-label="Example: ${s.title.toLowerCase()}">${tint(s.code)}</pre>
    </article>`).join("")}
  </div>
</section>

<section class="use" id="use" aria-labelledby="useTitle">
  <div class="wrap">
    <h2 id="useTitle">Use it in your own project</h2>
    <div class="cols">
      <div>
        <p>Copy three files to your site and there’s no server to run. Each recording comes with word timings and mouth shapes, so you can light up the words or move a character’s lips.</p>
        <ul class="files">
          <li><a href="./tts.js" download>tts.js</a> <span>The code you call, ${mb(size("tts.js").bytes)}</span></li>
          <li><a href="./tts.wasm" download>tts.wasm</a> <span>The engine, ${mb(size("tts.wasm").bytes)}, or ${mb(size("tts.wasm").compressed)} compressed</span></li>
          <li><a href="./overlays/neural.ttsn" download>neural.ttsn</a> <span>The natural voices and sounds, ${mb(size("overlays/neural.ttsn").bytes)}</span></li>
        </ul>
        <p>The engine also works alone. Without the voice file, it speaks from its model of the human vocal tract.</p>
        <p class="links"><a class="button" href="https://github.com/f2i-com/tts#readme">Read the guide</a> <a class="button plain" href="https://github.com/f2i-com/tts/releases">Get the release</a></p>
      </div>
      <pre tabindex="0" aria-label="Example code">${esc(CODE)}</pre>
    </div>

    <div class="faces">
      <div class="four" aria-hidden="true">${["ivy", "cedar", "pippa", "nell"].map((id) => `<img src="${faces}${id}-face.webp" alt="" width="96" height="96" loading="lazy">`).join("")}</div>
      <div>
        <h3>The faces come from bot.computer</h3>
        <p>It’s our maker for talking characters. Design one, give it a TTS voice, and add it to your website with a single file.</p>
      </div>
      <a class="button" href="https://bot.computer/">Make a character</a>
    </div>
  </div>
</section>

<section class="questions" id="questions" aria-labelledby="questionsTitle">
  <div class="wrap">
    <h2 id="questionsTitle">Good to know</h2>
    <dl>
      <div><dt>Is it free?</dt><dd>Yes. TTS is open source under the <a href="https://www.apache.org/licenses/LICENSE-2.0">Apache License 2.0</a>, voices included.</dd></div>
      <div><dt>Does my text go anywhere?</dt><dd>No. Your browser downloads the voices from this site, then makes the speech itself. Once they’ve loaded, it carries on without a connection.</dd></div>
      <div><dt>Which languages does it speak?</dt><dd>English. It reads numbers, dates, times and prices, and you can teach it how to say names.</dd></div>
      <div><dt>What do I need?</dt><dd>A current version of Chrome, Edge, Firefox or Safari. TTS uses your graphics card for plain speech when the browser allows it, and the processor for everything else.</dd></div>
      <div><dt>Can I make my own voice?</dt><dd>Yes. Start from any of the thirteen and change the pitch, pace, timbre and blend. Save the result as a small file and use it in your code.</dd></div>
      <div><dt>Can it listen as well?</dt><dd>The <a href="#${ANCHOR}">speech-to-speech demo</a> uses <a href="https://stt.computer/">STT</a>, our speech to text, to write down what you say. A TTS voice then reads it. It doesn’t copy your voice.</dd></div>
    </dl>
    <p class="credits">Pronunciations come from the CMU Pronouncing Dictionary. The four US speaker presets are measured from the CMU ARCTIC recordings. Type is set in Mona Sans. The sample recording and the speech recognition model in the speech-to-speech demo are used under CC BY 4.0. <a href="./NOTICE.txt">All credits</a></p>
  </div>
</section>
</main>
${foot}
<script type="module" src="./${stamp("cast.js")}"></script>
<script type="module" src="./${stamp("speech.js")}"></script>
<script type="module" src="./${stamp("app.js")}"></script>
</body>
</html>
`;
}

export const notFound = ({ stamp, shared }) => `${head({ stamp, base: "/", title: "Page not found | TTS", robots: '\n<meta name="robots" content="noindex">' })}
</head>
<body class="lost">
<main class="field">
  <div class="wrap">
    <a class="name" href="/">${mark}TTS</a>
    <img src="/${shared}people/theo.webp" alt="" width="520" height="605">
    <h1>There’s nobody at this address</h1>
    <p>The page may have moved. The voices are all on the front page.</p>
    <p><a class="button" href="/">Go to the voices</a></p>
  </div>
</main>
${foot}
</body>
</html>
`;
