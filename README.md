# AniSub

Subtitles for Japanese anime (or anything spoken in Japanese), made on your own computer.
Drop in an episode, pick what you want, and get an `.srt`, `.ass` or `.vtt` file, or a new video with the subtitles in it.

**You choose the output:** Japanese only, English only, or both together (English on top, Japanese under it, or the other way round).
**You choose where the English comes from:** an AI service you have a key for (best quality), or Whisper's own offline English (free, private, rougher).

## Run it

You need Python **3.10 to 3.13** (not 3.14 or newer: the speech libraries have no builds for them yet) and [ffmpeg](https://ffmpeg.org/download.html) (`ffmpeg` and `ffprobe` must run from a terminal).

- Windows: double-click `run-windows.bat` (it picks a suitable Python by itself if several are installed)
- Linux / macOS: `./run.sh`

The launcher checks on every start that what AniSub needs is there, and installs what is missing: the Python packages, the NVIDIA libraries when there is an NVIDIA card, and (Windows) ffmpeg, which AniSub downloads once into `data/bin` if it cannot find one. On Linux and macOS install ffmpeg with your package manager.

Your browser opens at <http://127.0.0.1:8421> (or the next free port if that one is busy; the black window says which). To pin one, set `ANISUB_PORT` or run `python -m anisub.server --port 9000`. The first episode downloads the speech model (about 0.5–3 GB, depending on the model).

**NVIDIA video card (much faster):** the launcher installs the GPU libraries by itself when it finds `nvidia-smi` (an up-to-date NVIDIA driver is needed). Without them AniSub uses the processor and picks a small model.
On a 4 GB card the default (Large v3 turbo, ~1.6 GB) fits; the full Large v3 needs 6 GB or more.

## How it works

1. **Listen.** ffmpeg takes the Japanese audio track out (the one tagged Japanese when a file has several), and [faster-whisper](https://github.com/SYSTRAN/faster-whisper) turns it into text with times. Voice-activity detection skips music and silence, and lines Whisper tends to invent over silence ("thanks for watching") are dropped when it was unsure.
2. **Shape.** Long lines are cut at punctuation and their time split in proportion; very short ones stay on screen long enough to read; nothing overlaps.
3. **Translate** (unless you chose Japanese only):
   - *AI*: any service that speaks the OpenAI chat format: Google Gemini (has a free tier), OpenAI, OpenRouter, or a local server. Lines go in batches of 30 with the lines just before them, your **glossary** (`田中 = Tanaka`) and notes about the episode, so names stay consistent and the tone carries on. Requests are few and paced: 40 lines each, at most 12 a minute by default (change both in Settings), slower still for a while after the service says it is overloaded. If the service is busy or unreachable partway, AniSub waits (30 s, 1, 2, 5, then 10 minutes) and carries on from the first line without English; nothing already translated is sent again. If it still fails, or the free daily allowance is used up, the episode keeps what it has and shows **Resume (N left)**: press it later (or tomorrow) to continue. A line the AI skips is asked for again.
   - *Offline*: Whisper's built-in "translate to English" pass, laid over the Japanese lines by time. English only (no Japanese) is a single pass. It has its own model setting (**Offline English model** in Settings, default Medium on a video card or Small on the processor): pick one from the list or type any faster-whisper model name or folder. It must be a Whisper that was trained to translate, so turbo, distil, Kotoba and `.en` models are refused with a clear message instead of giving Japanese or nonsense. Large v2 or v3 translate best but want a 6 GB+ card; only one model is kept in memory at a time.
4. **Edit.** The page plays the video with the subtitles on it; click any line to jump there, fix text or times, shift everything by a few tenths of a second, then download. "Translate again" redoes only the English (with a new glossary) without listening again.
5. **Export.** `.srt` / `.ass` / `.vtt`, or a new `.mkv` with Japanese and English as separate switchable tracks (nothing re-encoded), or the subtitles burned into the picture.

## Settings

Open **Settings** in the page: AI service, key, model, speech model, video card or processor, longest Japanese line, honorifics.
The key is saved in `data/settings.json` on this computer only (readable by your user), and is never sent back to the page.
Environment variables override the saved values: `ANISUB_API_KEY`, `ANISUB_BASE_URL`, `ANISUB_AI_MODEL`, `ANISUB_ASR_MODEL`, `ANISUB_DEVICE`, `ANISUB_DATA` (where data lives), `ANISUB_PORT`.

Your video is never uploaded anywhere. With the AI option, only the **Japanese text** of the lines (not audio or video) is sent to the service you chose.
Files given by path are read in place and never changed or deleted; removing an episode in the page only removes AniSub's copy of the subtitles (and an upload's copy of the video).

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

43 tests cover subtitle shaping and the file formats, the AI translation (against a stand-in service: batches, context, glossary, rate limits, bad keys, malformed answers), the job flow for every mode, uploads, editing, stopping, exports, and the engine's own code.

**Not verified here:** the real Whisper models (they could not be downloaded where this was built), a real AI service, NVIDIA GPU use, and Windows. Tests use a stand-in speech model and a stand-in AI service. Expect to find rough edges on your first real episode and report them.

## Limits

- Whisper can mis-hear fast, overlapping, shouted or whispered speech and songs; the editor is there for that.
- Subtitles come from speech only: on-screen signs and songs' lyrics are not read.
- A job at a time; the speech model uses the whole video card.

MIT licence.

## Small video cards and fully local use

* If a speech model does not fit your video card's memory (for example Large v3 on 4 GB), AniSub steps down to the next
  smaller one (Large → Medium → Small) by itself, even part-way through an episode, and remembers it.
* For a fully local AI translation, run [Ollama](https://ollama.com) or [LM Studio](https://lmstudio.ai), then in
  Settings pick it as the AI service. No key is needed for a service on this computer. Whisper unloads before the next
  step, but a large model still needs enough memory of its own; on a 4 GB card, prefer the offline translation.

### Two steps: listen, then translate

With the AI path, AniSub first listens (the speech model writes the Japanese), then lets go of the speech model so the
video card is free, and only then sends the Japanese to the translation model. Pointing the AI service at a model on this
computer (Ollama or LM Studio) therefore lets you use a translation model of your own choosing, one step at a time.
Local services are not rate-limited and may take up to 15 minutes per batch.

### Fully local, downloaded for you

* **Listening:** pick *Kotoba Whisper v2* as the speech model. It is made for Japanese, fits a 4 GB card, and is downloaded
  the first time it is used.
* **Translating:** install [Ollama](https://ollama.com), then in Settings choose *Ollama on this computer*. It is filled in
  with `translategemma:4b` (Google's translation model, about 3 GB); AniSub downloads it for you on first use. Type any
  other Ollama model name in the Model box to use that instead; it is downloaded the same way.

### Checking the names before translating

By default AniSub stops after it has written the Japanese (AI translation only). It finds the names in it, puts a suggested
English spelling for each into the glossary, and waits. Open the episode, check the spellings in the box, and press
**Continue to translation**. Untick *Stop after listening…* on the new-episode card to run straight through.

## How the translation is asked (and checked)

Some of this follows ideas from [rockbenben/subtitle-translator](https://github.com/rockbenben/subtitle-translator) (MIT), written again here.

* **Numbered tags.** Each line goes out as `[TRANSLATE_3]…[/TRANSLATE_3]` and comes back the same way, so an answer is tied to its
  line by number. The next few lines are sent as context only.
* **Checks on the answer.** A reply numbered from 1, a sentence stuffed into one line, a copied neighbouring Japanese line, or two
  neighbouring lines with identical English are not trusted; just those lines are asked again, one by one.
* **Names.** Only the glossary entries a request can use are sent. A line whose name came out spelled differently gets one strict
  retry, and a name left in Japanese is swapped for its English.
* **Local models** get 10 lines per request instead of 40.
* **TranslateGemma** (chosen automatically by its name, or in Settings → *How the AI is asked*) is sent its own one-line prompt,
  with no context or glossary (it does not follow instructions): through Ollama's raw mode, or the `/completions` endpoint of
  LM Studio, llama.cpp or vLLM. Names are applied afterwards by swapping any Japanese name left in the answer.
* **.ass looks.** Each language gets a font that has its letters (Yu Gothic for Japanese), with the choices Standard, Anime,
  Cinematic, Dark box and Large; the same choice applies to burned-in subtitles.

### Offline English and gaps

Whisper's English comes in its own sentences, which rarely match the Japanese lines one to one. AniSub shares each English
sentence out over the Japanese lines it covers (by time, cutting after punctuation). Where Whisper skipped a line entirely it
stays empty; **Resume** then fills just those lines with the AI if one is set up (a local one works), without listening again.
