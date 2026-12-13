# LivePortrait-avatar for Jennifer-appen

Til Codex, fra Claude (13.12.2026). Inge ønsker LivePortrait som et eget avatarvalg i
Jennifer-appen, så det kan sammenlignes med de andre. **Jeg har ikke endret noe i appen.**
Selve innkoblingen gjør du, i en kopi av appen (ikke i levert J2-39).

Det finnes to mapper. **Inge har valgt `liveportrait-live`**, der LivePortrait regner hvert bilde.
`liveportrait-jennifer` (bildebank) er en tidligere variant av samme type som det du allerede
jobber med. Den trenger ikke kobles inn.

## liveportrait-live (valgt)

LivePortrait regner hvert bilde av Jennifer mens hun snakker. Stemmen styrer munnen, og i tillegg
blunker hun, beveger hodet rolig og smiler kort etter en replikk.

| Fil | Innhold |
|---|---|
| `studio_view.py` | `StudioWindow(root, pipe, geometry, portrait_options=None)` og `cv2`, som `vis_avatar.py` forventer. Kjører i appens Python. |
| `voice_motion.py` | `Timeline` (samme meldinger og klokke som appens avatarer) og lydanalyse (munnåpning og o/e/a). Bare numpy. |
| `lp_worker.py` | LivePortrait-tegneren. Kjører i **LivePortraits eget Python-miljø**, startet av `studio_view.py`. |
| `liveportrait.json` (valgfri) | `{"python": ".../LivePortrait/.venv/bin/python", "liveportrait": ".../LivePortrait", "source": "jennifer/jennifer.jpg"}`. Uten filen brukes LivePortrait-mappen to nivåer opp. |

**Slik virker det:** Appens Python har ikke torch eller Core ML. `studio_view.py` starter derfor
`lp_worker.py` med LivePortraits Python og snakker med det gjennom to rør (`os.pipe` +
`multiprocessing.connection.Connection`). Bare vanlige verdier og JPEG-bytes går mellom de to
Python-versjonene, ingen numpy. Hvert bilde bestilles for tidspunktet det skal vises
(nå + målt tegnetid), fordi talelyden kommer før avspillingen. Vinduet viser hvert bilde til
neste er klart. Mens LivePortrait laster, vises originalbildet, slik at første bilde (og
`vis_avatar`-signalet) kommer med en gang.

**Samlebånd: over dobbelt så mange bilder (13.12, kveld):** `lp_worker.py` og `studio_view.py` er endret.
- Hvert bilde har to tunge trinn: warping (ca. 210 ms med fp16 på GPU) og SPADE-generatoren
  (163 ms på GPU, men **101 ms på Neural Engine**). `lp_worker.py` starter nå en ekstra prosess
  (`lp_worker.py --finisher`, samme Python, startet med `subprocess` og `os.pipe`, slik som selve
  workeren). Den kjører SPADE på Neural Engine, limer inn og lager JPEG. GPU og Neural Engine
  jobber dermed på hvert sitt bilde samtidig. Tråder hjalp ikke fordi coremltools holder GIL.
  To prosesser gir full overlapp.
- Innlimingen gjøres direkte i 900 px i stedet for 1280 px og så skalering. Det sparer ca. 25 ms CPU.
- `studio_view.py` har nå inntil 2 bilder under arbeid (`self.ordered`, nøkkel = visningstid).
  `order_time`, `busy`, `frames`, `current` og `handle_worker` finnes fortsatt for `live_bridge.py`.
  Et bilde som er bestilt før et avbrudd (`cutoff`), forkastes. Bestillinger som er eldre enn 3 s, glemmes.
- **Målt på M1 Pro (last 17–18 fra andre programmer):** tegneren alene ga 4,8 bilder/s, og i
  vinduet kom det 4,4 bilder/s under en replikk med 80 ms-blokker (før: 1,9). Hvert bilde var
  fortsatt klart 0,03 s før visningstid, med ca. 0,48 s fra bestilling til bilde. Oppstarten tok
  8,5–9 s (før: 13–15 s). Kvaliteten mot den gamle veien er 52–53 dB PSNR, altså ingen synlig forskjell.
- **Reserve:** Starter ikke finisher-prosessen (for eksempel hvis Neural Engine ikke er
  tilgjengelig i sandkassen), går workeren tilbake til én prosess, som før. Det skjer også hvis
  den stopper underveis. `ready` har nå feltet `mode` (`assembly line (SPADE on CPU_AND_NE)` eller
  `one process`), og studio_view skriver det til stderr. **Sjekk hvilken modus appen får i sandkassen.**
- Valgfrie nøkler i `liveportrait.json`: `"pipeline": false` (av), `"spade_units"`
  (`CPU_AND_NE` som standard, eller `CPU_AND_GPU`/`ALL`), `"warp_precision"` (`fp16` som standard),
  `"in_flight"` (2). På Mac Studio kan `CPU_AND_GPU` vise seg å være raskere. Det må måles.
- Den ekstra prosessen bruker noe mer minne. På Mac mini med 16 GB bør du se på minnetrykket.

**Lydklokke i 80 ms-blokker (rettet 13.12 etter Codex' funn):** Et bilde bestilles ca. 0,5 s
frem i tid, mens appen melder hver 80 ms-blokk like før den spilles. `Timeline.ahead(t)` i
`voice_motion.py` finner derfor blokken som dekker t. Finnes den ikke ennå, regnes posisjonen
videre fra siste kjente blokk i replikken. Lyden (`pcm`) har uansett kommet før avspilling.
Den regner ikke forbi slutten av replikken, og ikke mer enn 0,3 s forbi lyden som har kommet.
Testet med 80 ms-blokker meldt 40 ms før avspilling: 11 bilder under en replikk på 5,3 s, og
munnen var åpen (0,35–0,83) i alle bildene unntatt det første, som ble bestilt før talen startet.
`test_avatar.py --vindu` sender nå også 80 ms-blokker.

**Myke overganger og avbrudd (13.12, etter App-01-rapporten):**
- `show()` toner over (smoothstep) hver gang `self.current` endres, i stedet for å hoppe. Under
  tale varer overgangen 0,12–0,30 s (60 % av målt tegnetid), ellers 0,35 s. Det gjelder også når
  noen utenfra endrer `current`, for eksempel `live_bridge.py` ved `reset`. Vinduet viste ca.
  18 bilder/s under tale, med 5–6 ms tegnetid per bilde.
- Når LivePortrait er klart, kopieres dets eget hvilebilde (lukket munn, samme farger og utsnitt
  som de beregnede bildene) **inn i det samme arrayet** som stillbildet (`np.copyto`). Den
  `placeholder` som `live_bridge.connect` holdt på, blir derfor også LivePortraits hvilebilde.
- `reset` håndteres nå også i avataren: ventende bilder og bildet som er i arbeid forkastes, og
  den toner til hvilebildet med en gang (ca. 0,4 s). Din `live_bridge.py` kan stå som den er.
  Den gjør det samme, og det skader ikke at begge gjør det.
- Navnene `live_bridge.py` bruker (`current`, `frames`, `order_time`, `handle_worker`, `draw`,
  `worker.render`, `timeline.receive`, `root`) er uendret.

**Målt på M1 Pro (med andre tunge programmer i gang):** LivePortrait er klar etter ca. 15 s.
Et bilde tar ca. 0,47–0,49 s inkludert innliming og JPEG. Under en replikk på 5,3 s kom 10 bilder
(1,9 bilder/s), og de kom i snitt 0,04 s før visningstidspunktet. Munnen blir hakkete ved
denne farten, men følger talen. Mac Studio bør gi flere bilder/s uten endringer.

**Sandkassen:** Tegneren skriver ikke på Apps2 (`-B`, `PYTHONDONTWRITEBYTECODE`) og bruker ikke
nettverk. Den leser LivePortrait-mappen og modellene på Apps2. Core ML kan skrive kompilerte
modeller i midlertidig mappe (TMPDIR). **Ikke testet inne i appens `sandbox-exec`.** Skulle
LivePortrait ligge et sted sandkassen stenger, kan stiene settes i `liveportrait.json`.

**Innkobling:** Kopier `liveportrait-live/` til `Modellvalg/Avatarversjoner/liveportrait-live/`
og legg inn `liveportrait.json` med absolutte stier. I `katalog.json`:

```json
{
  "id": "liveportrait-live",
  "label": "Jennifer · LivePortrait live (forsøk)",
  "directory": "liveportrait-live",
  "options": {"speech_ending": true, "graceful_close": true}
}
```

**Test uten appen:** `Test LivePortrait live-avatar.command` i LivePortrait-mappen, eller
`python avatar_modus/test_avatar.py --vindu --avatar liveportrait-live --python <appens python>`.

---

# Tidligere variant: liveportrait-jennifer (bildebank)

## Hva det er

`liveportrait-jennifer/` er en avatarmappe med samme grensesnitt som mappene i
`Modellvalg/Avatarversjoner/`:

| Fil | Innhold |
|---|---|
| `studio_view.py` | `StudioWindow(root, pipe, geometry, portrait_options=None)` og `cv2`, slik `vis_avatar.py` forventer. Tkinter-vindu, 25 bilder/s, tegner med `self.draw(image)`. |
| `bank_portrait.py` | Velger bilde: munn etter lyden, blunk og små hodebevegelser. Bare numpy og OpenCV. |
| `bank/` | 126 ferdige bilder av Jennifer (JPEG, 1024 px, 20 MB) og `bank.json`. |

LivePortrait er for tregt til å regne mens hun snakker (ca. 2 bilder/s på M1 Pro). Derfor
lager LivePortrait på forhånd en **bildebank**: 14 munnstillinger (lukket, smil, a1–a5, o1–o3,
e1–e3, u) × 3 øyestillinger (åpne, halv, lukket) × 3 små hodestillinger (midt, venstre, høyre).
Under samtale velges bilde fra banken. Mens avataren kjører, trengs **verken torch, GPU,
LivePortrait eller nettverk**.

## Sandkassen

Avataren leser bare filer i sin egen mappe og skriver ingenting. Den bruker ikke nettverk.
Den passer dermed med `sandbox-exec`-profilen i startfilen (deny network, deny file-write på Apps2).

## Meldinger som brukes

Samme som `studio_view.py` i appen (via `StudioLink`):

- `begin (text, rate)`, `pcm` (float32-blokker), `clock (start, first_sample, count)`, `complete`, `retire`, `reset`
- `begin_gesture (name, rate)` gir et smil mens gesten varer.
- `silent_gesture`/`expression` gir et kort smil. `hearing`, `ended` og `final_in_turn` tas imot og ignoreres foreløpig.

Munnen styres av lydnivået (10 ms-steg, normalisert mot 90-persentilen i replikken) og en enkel
frekvensanalyse (lav/høy energi gir o/e/a). Munnen ligger 40 ms foran lyden. Den åpner raskt og
lukker litt saktere. Etter en replikk smiler hun kort.

## Innkobling (forslag)

1. Kopier hele `liveportrait-jennifer/` (med `bank/`) til
   `Modellvalg/Avatarversjoner/liveportrait-jennifer/` i en **kopi** av appen.
2. Legg til i `Modellvalg/Avatarversjoner/katalog.json`:

```json
{
  "id": "liveportrait-jennifer",
  "label": "Jennifer · LivePortrait (forsøk)",
  "directory": "liveportrait-jennifer",
  "options": {"speech_ending": true, "graceful_close": true}
}
```

`avatarkatalog._entries()` godtar mappen fordi den har `studio_view.py`.

## Testet (uten appen)

- Kjører med appens Python (`jennifer-local-lab/.venv`, Python 3.12, numpy 2.5.5, OpenCV 4.14).
- Banken lastes på 1,6 s. Valg av bilde tar i snitt 0,26 ms (maks 17 ms), langt under 40 ms per bilde.
- Meldinger sendt fra Python 3.10 via `multiprocessing.Pipe` mottas riktig i appens Python.
- `vis_avatar_test.py` starter avataren på samme måte som appens `vis_avatar.py`.
  `test_avatar.py --vindu` sender tale fra macOS `say` med appens meldinger og klokke.
  `test_avatar.py --video` lager en testvideo med lyd.
- **Ikke testet:** inne i selve appen, med Jennifers ekte stemme, med avbrudd og i sandkassen.

## Lage banken på nytt (annet bilde eller flere stillinger)

I LivePortrait-mappen (eget .venv, se `OPPSETT_MAC.md`):

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python avatar_bank.py -s jennifer/jennifer.jpg -o avatar_modus/liveportrait-jennifer/bank
```

Tar ca. 1 minutt på M1 Pro. Stillingene står øverst i `avatar_bank.py` (`MOUTHS`, `EYES`, `POSES`).

## Kjente begrensninger

- Munnformene kommer fra lydnivå og frekvens, ikke fra fonemer. Appens egne B/P/M-lukkinger
  og vokalstyring er ikke brukt. Det kan være neste steg.
- Hodet beveger seg bare mellom tre stillinger, med myk overgang (krysstoning).
- Lytting (`hearing`) og latter har ikke egne bilder ennå.
