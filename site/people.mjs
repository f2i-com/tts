// The thirteen named voices, in the order they stand in the photo.
// card: the studio card that selects the voice. hz: its speaking pitch. about: how it sounds.
// npm run build checks this list against the studio and writes speech-demo/voices.js from both.
export const PEOPLE = [
  // back row
  { id: "rowan", card: "neural:Rowan", kind: "Deep", hz: 74, about: "Deep and unhurried, with the lowest voice here", says: "Good day. I'm Rowan. I have the lowest voice here, so lean in." },
  { id: "june", card: "neural:June", kind: "Warm", hz: 168, about: "Warm and steady", says: "Hi, I'm June. If I say a name wrong, you can teach me the right way." },
  { id: "basil", card: "profile:qwen_basil", kind: "Deep", hz: 90, about: "Deep, dry and measured", says: "I'm Basil. I read bedtime stories, weather reports, and very long emails." },
  { id: "mara", card: "profile:qwen_mara", kind: "Mellow", hz: 169, about: "Mellow and easy-going", says: "I'm Mara. Put me in a scene with the others, and we'll take turns." },
  { id: "theo", card: "neural:Theo", kind: "Brisk", hz: 104, about: "Low but light, and quick to the point", says: "I'm Theo. We can all sing, too. There's a piano down in the studio." },
  { id: "nell", card: "neural:Nell", kind: "Bright", hz: 214, about: "Bright and clear", says: "I am Nell. I began as a handful of settings. You could make the next one of us." },
  { id: "alice", card: "neural:Alice", kind: "Dry", hz: 154, about: "Low and warm, with a dry delivery", says: "I'm Alice. I was told this would be a quiet little experiment." },
  // front row
  { id: "cedar", card: "profile:qwen_cedar", kind: "Warm", hz: 117, about: "Warm and relaxed", says: "I'm Cedar. All thirteen of us share one voice model, and it's under five megabytes." },
  { id: "pippa", card: "profile:qwen_pippa", kind: "Playful", hz: 229, about: "High and playful", says: "I'm Pippa! I can gasp, whistle, and do this. [giggle]" },
  { id: "ryan", card: "profile:qwen_male", kind: "Lively", hz: 112, about: "Lively and friendly", says: "Hi, I'm Ryan. Your own computer is making my voice, right now." },
  { id: "ivy", card: "profile:qwen_ivy", kind: "Bright", hz: 211, about: "Bright and quick", says: "Hi, I'm Ivy! Watch my lips. They follow every sound I make." },
  { id: "kit", card: "profile:qwen_kit", kind: "Brisk", hz: 136, about: "Brisk and youthful", says: "Kit here. Speed me up, slow me down, change my pitch. I don't mind." },
  { id: "serena", card: "profile:qwen_female", kind: "Soft", hz: 187, about: "Soft and calm", says: "Hello, I'm Serena. Whatever you type for me to say stays on your device." },
];

export const PHOTO_SCENE = `[mara, reassuring] Right, everyone, squeeze in for the photo.
[kit, excited] Can I go at the front?
[rowan, calm] You're already at the front, Kit.
[pippa, playful] Smile, Basil!
[basil, serious] This is me smiling.
[june, happy] [giggle] It really is.
[theo] Nobody blink.
[serena, calm] My eyes are watering.
[nell] I don't blink.
[alice, serious] I was told there would be fewer people.
[cedar, curious] Hang on. Who's holding the camera?
[ivy, cheerful] It's on a timer!
[ryan, happy] Three, two, one.`;
