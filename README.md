# SSCV Studio assets

The Store of the SSCV Studio app: fonts, music, sound effects and video backgrounds that the app downloads when the person asks for them.
Everything here is free to use in any video, including videos that earn money.

| Folder | What | Licence |
|---|---|---|
| `fonts/` | 275 font families from Google Fonts, hinting removed (smaller files, same letters); a preview picture of each | SIL Open Font Licence or Apache 2.0; the licence file of each family is next to its fonts |
| `video/` | 120 video loops (8 s, 1080x1920, seamless) and 80 background pictures made as code for SSCV Studio; `video/catalogue.json` is the list | CC0 (public domain) |
| `sfx/` | 669 sound effects in 19 kinds, chosen from Freesound's CC0 sounds, trimmed and set to -1 dB peak | CC0 (public domain); the source page of each is in `catalogue.json` |
| `music/` | The original tracks made for SSCV Studio and 66 CC0 tracks from Freesound, set to about -14 LUFS | Originals (and the 56 `s_*.ogg` tracks, CC0): free, no credit needed. CC0 tracks: public domain; the source page is in `catalogue.json` |

Files that the SSCV Studio app downloads when the person asks for them. Nothing here is sent anywhere by the app; it only reads.

## Music (`music/`)

- `music/catalogue.json` is the list the app reads when the Online music tab is opened. Every track has an `id`, a `name`, a `mood`,
  the `file`, its length in seconds (`sec`), the countries it is liked in (`regions`, two capital letters, `"*"` for everywhere) and
  its place in the trending list (`trend`, 1 is the hottest, 0 means not trending).
- Every sound file is an original piece made for SSCV Studio. They are written as code (see `tools/`) and made from synthesised
  sounds only: no sample, no recording and no part of any existing song is used. They are free to use in any video, including
  videos that earn money, and no credit is needed.
- The app downloads a file when it is chosen and keeps it, so it plays without internet from then on.

### Adding a track

1. Put the new `.ogg` file in `music/`.
2. Add a line for it in `catalogue.json` (copy a line and change it). The `id` may hold only letters, digits, `_` and `-`.
3. Commit. The app shows the new track the next time the tab is opened.

To change what is trending in a country, change the `trend` numbers and the `regions` of the tracks.

The `s_*.ogg` tracks and everything in `video/` are made by the scripts in `tools/assets/` of the app's repository.

## Tools (`tools/`)

`engine.py` is the small synthesiser and mixer, `styles.py` has the tracks, `build.py` renders them and `make_catalogue.py` writes
the list. They need Python with numpy and scipy, and ffmpeg with libvorbis.

```
python3 tools/build.py out            # render every track into ./out
python3 tools/make_catalogue.py out   # write out/catalogue.json
```

Every file is checked after the encode: about -14 LUFS and a peak lower than -1 dB, so a phone never clips it.
