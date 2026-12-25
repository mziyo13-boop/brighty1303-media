# make_video.py

Turns a JSON file into a finished video: animated text and charts, AI narration, captions and music. Everything is made by code, on your own computer, for free.

```bash
pip install -r requirements.txt
python make_video.py examples/words.json              # -> out/words.mp4 (vertical)
python make_video.py examples/words.json --size 16:9  # long-form shape
python make_video.py examples/words.json --still 5    # one PNG at 5 seconds
python make_video.py examples/words.json --no-voice   # no narration
```

The first run downloads the voice model (about 325 MB) to `~/.cache/make_video`. After that it works offline.

## Make your own video

Copy `examples/words.json` and edit it. Each scene lasts as long as its `say` text takes to read.

Top level: `size` (`9:16`, `16:9`, `1:1`), `voice`, `speed`, `music` (0 to 1, 0 = off), `theme` (`bg`, `ink`, `accent`), `fonts` (`bold`, `semi`: paths to font files), `scenes`.

| Scene `type` | Needs | Shows |
|---|---|---|
| `title` | `text` | One large statement. `*words in stars*` are highlighted |
| `list` | `items`, optional `text` | Lines that appear one by one |
| `bars` | `bars`: `[{"label", "value", "accent"}]`, optional `text` | Horizontal bar chart |
| `dots` | `value`, `total`, optional `per_dot`, `text`, `note` | A number, and a field of dots filling up to it |

Every scene also takes `say` (narration and captions), `source` (small citation at the top), `invert` (swap the colours) and `seconds` (minimum length).

## Voices

`am_michael`, `am_adam`, `af_heart`, `af_bella` (American), `bm_george`, `bf_emma` (British). The [full list](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) also has Spanish, French, Hindi, Italian and Portuguese. Korean and Uzbek are not available in this model; use `--no-voice` for those, and for Korean set `fonts` to a Korean font.

## Licences

The Kokoro voice model is Apache 2.0 and the Inter font is under the OFL (`fonts/OFL.txt`). The music is synthesised by the script.
