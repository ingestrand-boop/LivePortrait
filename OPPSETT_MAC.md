# Oppsett av LivePortrait (Jennifer) på Mac – slik det ble gjort

Satt opp 13.12.2026 på MacBook Pro M1 Pro, 32 GB, macOS 26.6. Følg dette for å gjenskape miljøet
på en annen Mac med Apple Silicon (f.eks. Mac Studio).

## Prinsipp: alt holdes adskilt

- Python-pakkene ligger bare i `LivePortrait/.venv`.
- ffmpeg og ffprobe ligger bare i `LivePortrait/tools/ffmpeg/`.
- Ingen globale miljøvariabler, `.zshrc` eller Homebrew-pakker er endret.
- Eneste spor utenfor mappen: Python 3.10 i `~/.local/share/uv/python/` og snarveien
  `~/.local/bin/python3.10` (lagt dit av `uv`).

## Hvorfor ikke Homebrew?

Homebrew på MacBooken er Intel-versjonen (`/usr/local`, kjører via Rosetta). Python derfra blir
Intel-kode og kan ikke bruke Apple-GPU-en (MPS) eller Core ML skikkelig. `brew install ffmpeg`
feilet også (Intel-Homebrew på denne macOS-versjonen har bare «Tier 3»-støtte).
Har Mac Studio en ekte Apple Silicon-Homebrew (`/opt/homebrew`), kan den brukes i stedet,
men oppskriften under fungerer uansett.

## Komponenter og versjoner

| Del | Versjon | Kilde |
|---|---|---|
| uv | 0.12.13 | https://docs.astral.sh/uv/ |
| Python | 3.10.21, arm64 | `uv python install 3.10` |
| PyTorch | 2.3.0 (MPS virker) | requirements_macOS.txt |
| MediaPipe | 1.4.0 | requirements_base.txt |
| coremltools | 9.0 | requirements_macOS.txt |
| ffmpeg / ffprobe | 9.1, arm64, signert | https://ffmpeg.martin-riedl.de (release-bygg) |
| Kode | gren `mediapipe-face-detection`, commit 353863d | github.com/ingestrand-boop/LivePortrait |

Alle Python-pakkene med eksakte versjoner står i `requirements_lock_macOS_arm64.txt`.

SHA256 for ffmpeg-filene (sjekket mot `.sha256`-filene på nettstedet):
- `ffmpeg.zip`: `1f66e9a690a7f1c9e60b012379f8869c11818d1797f45b21dbb2f2564ba61ae1`
- `ffprobe.zip`: `6ef2df5f575042923a28537ab37adf936f28bf3e7b85de23a1447ed447ec1dbd`

## Oppskrift

```bash
# 1. Kode
git clone -b mediapipe-face-detection https://github.com/ingestrand-boop/LivePortrait.git
cd LivePortrait

# 2. Python 3.10 (arm64) og eget miljø
uv python install 3.10
uv venv --python 3.10 .venv

# 3. Pakker (eksakte versjoner fra låsefilen)
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements_lock_macOS_arm64.txt
#    (alternativt de løse kravene: -r requirements_macOS.txt huggingface_hub)

# 4. ffmpeg og ffprobe i prosjektmappen
mkdir -p tools/ffmpeg/dl && cd tools/ffmpeg/dl
B=https://ffmpeg.martin-riedl.de/download/macos/arm64/1795207104_9.1
for f in ffmpeg ffprobe; do curl -fsSLO $B/$f.zip; curl -fsSLO $B/$f.zip.sha256; shasum -a 256 -c $f.zip.sha256; done
cd .. && unzip -o dl/ffmpeg.zip && unzip -o dl/ffprobe.zip && cd ../..

# 5. Vekter (ca. 640 MB)
.venv/bin/hf download KlingTeam/LivePortrait --local-dir pretrained_weights --include "liveportrait/*"

# 6. Core ML-modeller (ca. 1,5 min)
.venv/bin/python export_coreml.py
```

`--index-strategy unsafe-best-match` trengs fordi `uv`, i motsetning til `pip`, ellers bare ser på
den første pakkekilden (PyTorch sin) og ikke finner f.eks. `tqdm==4.66.4`.

## Kjøre

Hver gang i en ny Terminal:

```bash
cd /sti/til/LivePortrait
source .venv/bin/activate
export PATH="$PWD/tools/ffmpeg:$PATH"
```

Raskeste innstilling med uendret kvalitet på M1 Pro:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python inference.py -s bilde.jpg -d assets/examples/driving/d0.mp4 \
  --flag_use_coreml --coreml_warping_precision fp32 --coreml_compute_units CPU_AND_GPU
```

På Mac Studio bør du kjøre `PYTORCH_ENABLE_MPS_FALLBACK=1 python benchmark_speed.py` på nytt,
fordi den raskeste innstillingen kan være en annen der.

## Hastighetsmåling på M1 Pro (benchmark_speed.py)

| Innstilling | ms/bilde | fps | Kvalitet |
|---|---|---|---|
| PyTorch standard (float32) | 1450 | 0,7 | 99 dB (referanse) |
| PyTorch + egen grid_sample (float32) | 1251 | 0,8 | 129 dB |
| PyTorch float16 (begge varianter) | feilet* | – | – |
| Core ML fp16, ALL (Neural Engine) | 643 | 1,6 | **13,7 dB – ødelagt bilde** |
| Core ML fp16, CPU_AND_GPU | 757 | 1,3 | 51 dB (ikke synlig forskjell) |
| Core ML fp32, ALL | 803 | 1,2 | 55 dB |
| **Core ML fp32, CPU_AND_GPU** | **755** | **1,3** | **79 dB – valgt** |

Kvalitet: over 40 dB = ingen synlig forskjell.

Testanimasjon med valgt innstilling (`s9.jpg` + `d0.mp4`, 78 bilder): 1 min 26 s totalt, inkludert
lasting av modeller og analyse av styrevideoen. Resultatet så riktig ut (`animations/s9--d0_concat.mp4`).
Neste gang kan `-d assets/examples/driving/d0.pkl` brukes for å hoppe over analysen.

\* Rettet etterpå (se under). Ny måling etter rettingen:

| Innstilling | ms/bilde | fps | Kvalitet |
|---|---|---|---|
| PyTorch standard (float32) | 1303 | 0,8 | 99 dB (referanse) |
| PyTorch float16 (`--flag_mps_half`) | 1147 | 0,9 | 51,5 dB |
| PyTorch + egen grid_sample, float16 | 1165 | 0,9 | 51,4 dB |
| Core ML fp16, ALL (Neural Engine) | 652 | 1,5 | **13,7 dB – ødelagt bilde** |
| **Core ML fp32, CPU_AND_GPU** | **663** | **1,5** | **79 dB – fortsatt best** |

Tallene varierer en del fra kjøring til kjøring (Core ML fp32 målte 755 ms første gang).

## Rettet: `--flag_mps_half` krasjet

- `AvgPool3d(1, 2, 2)` i `src/modules/util.py` mangler for Apple-GPU-en i PyTorch 2.3 og gikk via
  prosessoren (også i float32), som ikke har float16-versjon. Den er byttet ut med en 2D-pooling per
  dybdelag, som gir nøyaktig samme svar (avvik 0) og kjører på GPU-en.
- `src/modules/grid_sample_3d.py`: posisjoner og vekter regnes alltid i float32, også når bildedataene
  er float16. PyTorchs egen 3D-`grid_sample` får float32 når den må via prosessoren.


## Raskere: 3D-konvolusjoner som 2D (`src/modules/conv3d.py`)

Måling av hver del viste at nesten all tid gikk i bevegelsesberegningen (`dense_motion`), som
består av 3D-konvolusjoner. De er trege på Apple-GPU-en. En 3D-konvolusjon med steg 1 er det samme
som én 2D-konvolusjon der dybdelagene stables som ekstra kanaler, så de er skrevet om slik. Vektene
er de samme, og resultatet er identisk med originalen (127 dB). Det brukes automatisk på Mac og i
Core ML-eksporten (`LP_CONV3D=native` slår det av).

Core ML-modellene må lages på nytt etter denne endringen: `python export_coreml.py`.

Beste av 8 kjøringer, warping og generator (M1 Pro, med andre programmer i gang):

| Innstilling | Før | Etter | Kvalitet |
|---|---|---|---|
| PyTorch float32 | 1200 ms | 772 ms | identisk |
| Core ML fp32, CPU_AND_GPU | 688 ms | **429 ms** | 78 dB |
| Core ML fp16, CPU_AND_GPU | 702 ms | **383 ms** | 48 dB (ingen synlig forskjell) |
| Core ML fp16, ALL (Neural Engine) | 825 ms, 13 dB (ødelagt) | 706 ms, 49 dB (riktig) | |

Full testanimasjon med `d0.pkl` (78 bilder): animasjonsdelen tok 47 s, cirka 0,6 s per bilde inkludert
innliming. Hele kjøringen tok 71 s med lasting av modellene.

## Startfiler (dobbeltklikk)

| Fil | Gjør |
|---|---|
| `Start LivePortrait.command` | Starter nettgrensesnittet med raskeste innstillinger (Core ML fp32, CPU og GPU) og åpner nettleseren. Bare denne maskinen. |
| `Start LivePortrait for Mac mini og nettverk.command` | Det samme, men åpent for Mac mini (Thunderbolt) og hjemmenettet. Ikke tilgjengelig fra internett. |
| `Mac mini - Åpne LivePortrait.command` | Kopieres til Mac mini. Åpner LivePortrait på MacBooken via Thunderbolt (`http://10.77.77.1:8890`), ellers via nettverksnavnet (`http://FAB-streamingmac-5.local:8890`). |

Første gang macOS åpner en `.command`-fil fra en annen maskin, kan den si at den ikke kan bekreftes:
høyreklikk, velg «Åpne» og bekreft.

## Pakkeversjoner for nettgrensesnittet

Gradio 5.1.0 virker ikke med nyeste `huggingface_hub`, `pydantic`, `fastapi` og `starlette`. Disse er
derfor festet i `requirements_base.txt`: `huggingface_hub>=0.34,<1.0`, `pydantic==2.10.6`,
`fastapi==0.115.4`, `starlette<0.42`.

## Lærdom fra test med Jennifer (`Jennifer-startbilde.jpg`, 1408×1408)

- Nærbilde rett forfra fungerer svært godt: identitet, hår og øreringer holder seg stabile.
- Utdata blir 1280×1280 (bildet skaleres ned til maks 1280 piksler).
- `.pkl`-maler i nytt format (`d0.pkl` m.fl.) virker. De gamle malene `talking.pkl`, `wink.pkl`,
  `laugh.pkl`, `shy.pkl` osv. gir `KeyError: 'c_d_eyes_lst'` (eldre format).
- Tid: med `.pkl` ca. 0,6 s per bilde. Med en ny `.mp4` kommer analyse av styrevideoen i tillegg, og
  innlimingen i det store bildet koster ekstra: en styrevideo på 7 s tok 3–4 minutter første gang.

## Live-test med webkamera (`live_webcam.py`)

Dobbeltklikk på `Jennifer live (webkamera).command`. Jennifer følger ansiktet ditt live (512×512,
uten innliming). Se rett fram med nøytralt ansikt i starten; `r` kalibrerer på nytt, `q` avslutter.

- Terminal må ha kameratillatelse (Systeminnstillinger > Personvern og sikkerhet > Kamera), og
  Terminal må startes på nytt (Cmd+Q) etter at tillatelsen er gitt.
- Virtuelle kameraer (Wirecast, Blackmagic) kan ligge foran FaceTime-kameraet. Skriptet prøver
  kamera 0–3 og bruker det første som gir et ekte bilde (`--camera N` velger selv).
- Fart på M1 Pro med Core ML fp32, mens andre tunge programmer kjørte: ca. 2 bilder/s (≈480 ms per
  bilde). fp16 var ikke raskere. Fartsmåling uten kamera:
  `python live_webcam.py -d assets/examples/driving/d20.mp4 --no_window --max_frames 40 --flag_use_coreml`
