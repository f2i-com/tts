// The faces of the voices: one large in the studio, and all thirteen in the photo at the top.
//
// The studio (app.js) finds this as globalThis.ttsSite and calls frame() on every animation frame
// with the speech that is playing. TTS reports the mouth 200 times a second, and the avatars from
// bot.computer read the same values, so the lips here are the ones that shaped the sound.
import {
  isAvatarAction, sampleSpeechAt, setAvatarMood, triggerAvatarEmote,
} from "../speech-demo/avatars/avatar-renderer.js";
import { LOOKS, faceFor, rememberFace } from "../speech-demo/looks.js";
import { Seat } from "../speech-demo/seat.js";
import { PEOPLE, PHOTO_SCENE } from "./people.mjs";

const $ = (id) => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const nameOf = (id) => id[0].toUpperCase() + id.slice(1);
const person = new Map(PEOPLE.map((p) => [p.id, p]));
const picture = (file) => new URL(`../speech-demo/people/${file}.webp`, import.meta.url).href;

// ------------------------------------------------------------------ avatars

// Up to two seats, so the next speaker is ready before their line starts.
class Seats {
  constructor(orbitControls) {
    this.orbitControls = orbitControls;
    this.all = [];
    this.current = null;
  }

  find(who) {
    return this.all.find((s) => s.who === who);
  }

  // `spare` asks for a seat without giving up the current one.
  take(who, spare = false) {
    let seat = this.find(who);
    if (!seat) {
      if (!this.all.length || (spare && this.all.length < 2)) this.all.push((seat = new Seat(this.orbitControls)));
      else seat = this.all.find((s) => s !== this.current) || this.all[0];
      seat.cast(who);
    }
    return seat;
  }
}

const inView = new Set();
const watcher = new IntersectionObserver((entries) => {
  for (const e of entries) e.isIntersecting ? inView.add(e.target) : inView.delete(e.target);
}, { rootMargin: "80px" });

// Where the pointer is from the middle of an element, for the eyes to follow.
const mouse = { x: 0, y: 0, at: -1e9 };
addEventListener("pointermove", (e) => {
  if (e.pointerType === "mouse") Object.assign(mouse, { x: e.clientX, y: e.clientY, at: performance.now() });
}, { passive: true });
function lookAt(el, now) {
  if (now - mouse.at > 4000) return null;
  const box = el.getBoundingClientRect();
  return {
    active: true,
    nx: (mouse.x - box.left - box.width / 2) / Math.max(320, innerWidth / 2.4),
    ny: (mouse.y - box.top - box.height * 0.3) / Math.max(280, innerHeight / 2.2),
  };
}

// ------------------------------------------------------------------ who is speaking

// Delivery words in a script line, and the expression that goes with them.
const MOODS = {
  happy: "happy", cheerful: "happy", delighted: "happy", playful: "happy", bright: "happy", friendly: "happy",
  excited: "excited", calm: "calm", reassuring: "calm", gentle: "calm", relieved: "calm", soft: "calm", warm: "calm",
  serious: "serious", dramatic: "serious", angry: "serious", sad: "sad",
};
const MOVES = { surprised: "surprised", curious: "tilt", hesitant: "tilt" };

function segmentAt(speech, t) {
  let found = -1;
  const segments = speech?.segments || [];
  for (let i = 0; i < segments.length; i++) if (t >= segments[i].start) found = i;
  return found < 0 && segments.length ? 0 : found;
}

// Each speaker's delivery words, in the order the lines are written.
function deliveries(source) {
  const lines = [];
  for (const [, tag] of String(source || "").matchAll(/\[([a-z_0-9 ,=+.-]+)\]/gi)) {
    const [who, ...words] = tag.toLowerCase().split(/\s*,\s*/);
    if (faceFor(who)) lines.push({ who, words });
  }
  return lines;
}

// Captions come from the words as they were spoken, a few at a time.
const captions = new WeakMap();
function captionsFor(speech) {
  if (captions.has(speech)) return captions.get(speech);
  const groups = [];
  let group = null;
  let segment = -1;
  for (const w of speech.words || []) {
    const s = segmentAt(speech, (w.start + w.end) / 2);
    const gap = group ? w.start - group.end : 0;
    if (!group || s !== segment || gap > 0.22 || group.words.length >= 9) groups.push((group = { words: [], start: w.start, segment: s }));
    segment = s;
    group.words.push(w);
    group.end = w.end;
  }
  // The engine gives plain words, so take the capitals and commas from what was typed.
  const typed = String(speech.source || "").replace(/\[(?![a-z-]+\])[^\]]*\]/gi, " ").split(/\s+/).filter((x) => /[\p{L}\p{N}\]]/u.test(x));
  const isPerson = (x) => /^\[/.test(x) && faceFor(x.slice(1, -1));
  const plain = typed.filter((x) => !isPerson(x));
  const flat = groups.flatMap((g) => g.words);
  const bare = (x) => x.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
  const same = plain.length === flat.length && plain.every((x, i) => bare(x) === bare(flat[i].word));
  let i = 0;
  for (const g of groups) {
    g.text = g.words.map((w) => (same ? plain[i++] : w.word)).join(" ").replace(/\[([a-z-]+)\]/gi, "($1)");
  }
  captions.set(speech, groups);
  return groups;
}

// ------------------------------------------------------------------ the studio's stage

const stage = { box: $("faceStage"), seats: null, mode: "3d", standIn: "ryan" };
if (stage.box) watcher.observe(stage.box);

function showOnStage(who, now, sample, pitch, next) {
  const { box } = stage;
  // Until someone is there in person, their picture stands in.
  if (!stage.seats && stage.standIn !== who) {
    stage.standIn = who;
    box.querySelector(".stand-in").src = picture(who);
  }
  if (!inView.has(box) || !box.clientWidth) return;
  stage.seats ??= new Seats(true);
  const { seats } = stage;
  const seat = seats.take(who);
  if (seat !== seats.current) {
    if (!seat.el.isConnected) box.prepend(seat.el);
    if (seats.current) seats.current.el.classList.add("waiting");
    seat.el.classList.remove("waiting");
    seats.current = seat;
  }
  const options = { renderMode: stage.mode };
  seat.draw(now, sample, pitch, options, sample ? null : lookAt(box, now));
  if (next && !seats.find(next)) {
    const spare = seats.take(next, true);
    if (spare !== seat) {
      spare.el.classList.add("waiting");
      if (!spare.el.isConnected) box.prepend(spare.el);
      spare.draw(now, null, pitch, options, null);
    }
  }
  return seat;
}

for (const button of document.querySelectorAll("#faceStyle button")) {
  button.onclick = () => {
    stage.mode = button.value;
    for (const b of document.querySelectorAll("#faceStyle button")) {
      b.classList.toggle("active", b === button);
      b.setAttribute("aria-pressed", String(b === button));
    }
    box3d();
  };
}
const box3d = () => stage.box?.toggleAttribute("data-turn", stage.mode === "3d");
box3d();

// Small pictures of everyone in the script or the choir. While one person speaks, only they are
// shown, so the row fades out. A choir sings together, so it stays.
let castKey = "";
function showCast(faces, who) {
  const row = $("castRow");
  if (!row) return;
  const key = faces.length > 1 ? faces.join() : "";
  if (key !== castKey) {
    castKey = key;
    row.replaceChildren(...(key ? faces : []).map((id) => {
      const img = new Image(40, 40);
      img.src = picture(`${id}-face`);
      img.alt = "";
      img.dataset.who = id;
      return img;
    }));
  }
  row.classList.toggle("quiet", Boolean(who));
}

// ------------------------------------------------------------------ the photo

const photo = {
  box: $("photo"), seats: null, speaking: "", chosen: "", lineKey: "", scene: false,
  people: new Map(Array.from(document.querySelectorAll("#photo .person"), (el) => [el.dataset.who, el])),
  note: "",
  names: new Map(Array.from(document.querySelectorAll("#names button"), (el) => [el.dataset.who, el])),
};
if (photo.box) watcher.observe(photo.box);

const INVITE = "Pick anyone to hear them";
function say(line, speaker = "") {
  const key = `${speaker}|${line}`;
  if (key === photo.lineKey) return;
  photo.lineKey = key;
  const name = document.createElement("b");
  name.textContent = speaker;
  $("caption").replaceChildren(...(speaker ? [name, " "] : []), line);
}

function sitInPhoto(seat, who) {
  const el = photo.people.get(who);
  if (seat.el.parentNode !== el) {
    seat.el.parentNode?.classList.remove("live");
    el.append(seat.el);
  }
  return el;
}

let lastIdle = 0;
function showInPhoto(who, now, sample, pitch, next) {
  if (!inView.has(photo.box)) return null;
  // At rest, half the frames are plenty, and with reduced motion the picture is enough.
  if (!sample) {
    if (calm.matches && !photo.seats) return null;
    if (now - lastIdle < 30) return photo.seats?.current;
    lastIdle = now;
  }
  photo.seats ??= new Seats(false);
  const { seats } = photo;
  const seat = seats.take(who);
  const el = sitInPhoto(seat, who);
  seat.draw(now, sample, pitch, {}, sample ? null : lookAt(el, now));
  if (seat !== seats.current || !el.classList.contains("live")) {
    seats.current?.el.parentNode?.classList.remove("live");
    el.classList.add("live");
    seats.current = seat;
  }
  if (next && !seats.find(next)) {
    const spare = seats.take(next, true);
    if (spare !== seat) {
      sitInPhoto(spare, next);
      spare.draw(now, null, pitch, {}, null);
    }
  }
  return seat;
}

function mark(map, who, name, value) {
  for (const [id, el] of map) value ? el.setAttribute(name, String(id === who)) : el.classList.toggle(name, id === who);
}

// ------------------------------------------------------------------ every frame

let cue = "";
let lastFace = "ryan";
function frame(info) {
  const { speech, t, now } = info;
  const playing = t >= 0 && speech;
  // The voice picked in the studio, by name or by the nearest pitch.
  let chosen = faceFor(info.card);
  if (!chosen) {
    const s = info.settings();
    chosen = faceFor("", s.gender, s.pitchHz) || lastFace;
  }
  lastFace = chosen;

  let who = chosen;
  let next = "";
  let sample = null;
  let pitch = person.get(chosen)?.hz || 150;
  if (playing) {
    sample = sampleSpeechAt(speech, Math.min(t, speech.duration), pitch);
    const segments = speech.segments || [];
    const at = segmentAt(speech, t);
    const seg = segments[at];
    if (seg) {
      who = faceFor(seg.voice, seg.voice ? seg.gender : "", seg.pitchHz) || chosen;
      if (/^chorus/.test(seg.voice || "")) who = info.parts?.length && info.parts[0] !== "current" ? faceFor(info.parts[0]) || chosen : chosen;
      pitch = seg.pitchHz || pitch;
      // Get the next speaker ready once this one is well under way.
      if (t - seg.start > 0.3) {
        for (let i = at + 1; i < segments.length && !next; i++) {
          const f = faceFor(segments[i].voice, segments[i].voice ? segments[i].gender : "", segments[i].pitchHz) || chosen;
          if (f !== who) next = f;
        }
      }
    }
  }

  const onStage = info.view === "tract" ? null : showOnStage(who, now, sample, pitch, next);
  const inPhoto = photo.box ? showInPhoto(who, now, sample, pitch, next) : null;

  // Expressions: how the line is delivered, and the sounds that aren't words.
  const at = playing ? segmentAt(speech, t) : -1;
  const cueKey = playing ? `${speech.duration}/${at}/${who}` : "";
  if (cueKey !== cue) {
    cue = cueKey;
    const seg = speech?.segments?.[at];
    const words = playing && seg ? lineFor(speech, at)?.words || [] : [];
    for (const seat of new Set([onStage, inPhoto])) {
      if (!seat) continue;
      setAvatarMood(seat.anim, words.map((w) => MOODS[w]).find(Boolean) || "");
      const move = seg?.sound || words.map((w) => MOVES[w]).find(Boolean);
      if (playing && move && isAvatarAction(move)) {
        triggerAvatarEmote(seat.anim, move, seg.sound ? Math.max(400, (seg.end - seg.start) * 1000 + 150) : 1400, now);
      }
    }
  }

  if (photo.wave && playing && inPhoto?.who === who) {
    photo.wave = false;
    if (!calm.matches) triggerAvatarEmote(inPhoto.anim, "wave", 1900, now);
  }

  // Everyone taking part. The studio may be set to a choir while one person speaks from the photo.
  const parts = playing && !speech.segments?.[at]?.singing ? null : info.parts;
  let faces = [];
  if (parts) faces = parts.map((p) => (p === "current" ? chosen : faceFor(p) || chosen));
  else if (speech?.segments && (playing || speech.segments.length > 1)) faces = speech.segments.map((s) => faceFor(s.voice, s.voice ? s.gender : "", s.pitchHz) || chosen);
  showCast([...new Set(faces)], playing ? (parts ? "" : who) : "");

  if (!photo.box) return;
  const speaking = playing && info.playing ? who : "";
  if (!playing && !busy) photo.scene = false;
  if (speaking) photo.note = "";
  if (speaking !== photo.speaking) {
    photo.speaking = speaking;
    photo.box.toggleAttribute("data-speaking", Boolean(speaking));
    mark(photo.people, speaking, "on");
    mark(photo.names, speaking, "on");
  }
  if (`${chosen} ${info.card}` !== photo.key) {
    photo.key = `${chosen} ${info.card}`;
    photo.chosen = chosen;
    mark(photo.names, person.has(info.card) ? chosen : "", "aria-pressed", true);
    // The ring and tick only go on a character whose own voice is selected.
    const own = person.has(info.card) ? info.card : "";
    mark(photo.people, own, "picked");
    $("chosen").textContent = own ? `${nameOf(own)} is selected.` : "";
  }
  setButtons(Boolean(speaking), info.label || nameOf(chosen));
  if (speaking) {
    // Keep to this speaker's own words, so a name never sits beside someone else's line.
    const own = captionsFor(speech).filter((g) => g.segment === at);
    const group = own.filter((g) => t >= g.start - 0.05).pop() || own[0];
    const seg = speech.segments?.[at];
    const name = seg?.voice && LOOKS[seg.voice] ? nameOf(seg.voice) : speech.segments?.length > 1 && seg?.voice ? seg.voice : info.label;
    if (group) say(group.text, name);
  } else if (!busy) say(photo.note || INVITE);
}

const scripts = new WeakMap();
function lineFor(speech, at) {
  if (!scripts.has(speech)) scripts.set(speech, deliveries(speech.source));
  // Lines and segments both run in order, but a sound splits a line in two.
  let line = -1;
  let voice = null;
  let afterSound = false;
  const lines = scripts.get(speech);
  for (let i = 0; i <= at; i++) {
    const seg = speech.segments[i];
    if (seg.voice !== voice || (!afterSound && !seg.sound)) {
      const from = lines.findIndex((l, n) => n > line && l.who === seg.voice);
      if (from >= 0) line = from;
    }
    voice = seg.voice;
    afterSound = Boolean(seg.sound);
  }
  return lines[line];
}

// ------------------------------------------------------------------ controls in the opening

let studio = null;
let waiting = null;
let busy = false;
let shown = "";
function setButtons(speaking, label) {
  const key = `${speaking}|${label}|${busy}`;
  if (key === shown) return;
  shown = key;
  $("hearBtn").textContent = `Hear ${label}`;
  $("hearBtn").disabled = busy;
  $("sceneBtn").textContent = speaking ? "Stop" : "Take the group photo";
  $("sceneBtn").disabled = busy;
}

let context = null;
/** The one audio context. It has to be opened during a click or tap. */
function audio() {
  context ??= new AudioContext();
  return context;
}

async function perform(job) {
  audio().resume();
  photo.note = "";
  if (!studio) {
    waiting = job;
    say("Getting the voices ready…");
    busy = true;
    setButtons(false, nameOf(job.who || photo.chosen || "ryan"));
    return;
  }
  busy = true;
  say(job.scene ? "Getting everyone in place…" : "One moment…");
  setButtons(false, nameOf(job.who || photo.chosen || "ryan"));
  // Let the message appear before the voices are made.
  await new Promise((done) => requestAnimationFrame(() => setTimeout(done)));
  let problem = "";
  try {
    problem = await studio.say(job);
  } catch (err) {
    problem = err.message || String(err);
  }
  busy = false;
  shown = "";
  photo.scene = Boolean(job.scene) && !problem;
  photo.wave = Boolean(job.wave) && !problem;
  if (problem) photo.note = `That couldn’t be spoken: ${problem}`;
  $("heroStatus").textContent = photo.note;
}

function hear(who) {
  if (busy) return;
  const typed = $("heroText").value.trim();
  perform({ who, card: person.get(who).card, text: typed || person.get(who).says, wave: !typed });
}

if (photo.box) {
  for (const [who, el] of [...photo.people, ...photo.names]) {
    el.addEventListener("click", () => (photo.speaking === who && !photo.scene ? studio?.stop() : hear(who)));
  }
  $("photo").addEventListener("pointerover", (e) => point(e.target.closest(".person")?.dataset.who));
  $("photo").addEventListener("pointerleave", () => point(""));
  $("names").addEventListener("pointerover", (e) => point(e.target.closest("button")?.dataset.who));
  $("names").addEventListener("pointerleave", () => point(""));
  $("heroForm").addEventListener("submit", (e) => {
    e.preventDefault();
    // A changed or invented voice has no line of its own, so it borrows its look-alike's.
    const text = $("heroText").value.trim();
    perform({ who: photo.chosen, card: "", text: text || person.get(photo.chosen || "ryan").says, wave: !text });
  });
  $("heroText").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("heroForm").requestSubmit();
    }
  });
  $("sceneBtn").onclick = () => (photo.speaking ? studio?.stop() : perform({ scene: true, text: PHOTO_SCENE }));
}
function point(who = "") {
  mark(photo.people, who, "near");
  mark(photo.names, who, "near");
}

for (const button of document.querySelectorAll("[data-script]")) {
  button.onclick = () => {
    if (!studio) return;
    studio.open($(button.dataset.script).textContent, button.dataset.mode);
  };
}

/** Called once the voices have loaded. */
function connect(api) {
  studio = api;
  busy = false;
  shown = "";
  document.documentElement.toggleAttribute("data-voices", true);
  if (waiting) {
    const job = waiting;
    waiting = null;
    perform(job);
  }
}

/** Brings the stage into view, and waits until the page has stopped moving. */
function toStage() {
  audio().resume();
  const el = document.querySelector(innerWidth > 1080 ? ".studio-grid" : ".stage");
  const from = scrollY;
  el.scrollIntoView();
  return new Promise((done) => {
    const timer = setTimeout(finish, 1200);
    // Already there, so there's no scrolling to wait for.
    const still = setTimeout(() => scrollY === from && finish(), 120);
    function finish() {
      clearTimeout(timer);
      clearTimeout(still);
      removeEventListener("scrollend", finish);
      done();
    }
    addEventListener("scrollend", finish);
  });
}

/** Called when a recording plays to its end. */
function finished() {
  if (!photo.scene) return;
  photo.scene = false;
  if (calm.matches || !inView.has(photo.box)) return;
  photo.box.classList.add("flash");
  setTimeout(() => photo.box.classList.remove("flash"), 900);
}

const pin = (name, card) => rememberFace(name, faceFor(card) || lastFace);

/** The picture on a voice card. */
function portrait(name) {
  const id = name.toLowerCase();
  return person.has(id) ? `<img class="vc-face" src="${picture(`${id}-face`)}" alt="" width="96" height="96" loading="lazy" decoding="async">` : "";
}

globalThis.ttsSite = { frame, audio, connect, toStage, finished, pin, portrait };
