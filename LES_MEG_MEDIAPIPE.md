# LivePortrait med MediaPipe (uten InsightFace)

Denne grenen (`mediapipe-face-detection`) bytter ut ansiktsdetektoren i LivePortrait.

| Del | Før | Nå |
|---|---|---|
| Finne ansiktet og grove landemerker | InsightFace `buffalo_l` (kun ikke-kommersiell bruk) | **Google MediaPipe Face Landmarker (Apache 2.0)** |
| Presise landemerker (203 punkter) | LivePortrait `landmark.onnx` (MIT) | uendret |
| Selve animasjonen | LivePortrait (MIT) | uendret |

Alt i menneske-modusen kan dermed brukes kommersielt. Dyre-modusen (X-Pose) er ikke endret
og fungerer uansett ikke på Mac.

## Hva er endret

- `src/utils/face_analysis_mediapipe.py`: ny modul. Den finner ansikter med MediaPipe og gjør de
  478 punktene i ansiktsnettet om til det vanlige 68-punktsformatet, som LivePortrait allerede støtter.
- `src/utils/cropper.py`: bruker den nye modulen i stedet for InsightFace.
- `src/config/crop_config.py`: `insightface_root` er erstattet med `mediapipe_model_path`.
- InsightFace-koden (`src/utils/dependencies/insightface`, `face_analysis_diy.py`) er fjernet.
- `requirements_base.txt`: `mediapipe` er lagt til. `requirements_macOS.txt`: `coremltools` er lagt til.
- Hastighet: se «Raskere på Mac» nedenfor.

MediaPipe-modellen (`pretrained_weights/mediapipe/face_landmarker.task`, rundt 4 MB) er med i zip-filen. Mangler den, lastes den ned
automatisk første gang du kjører programmet.

## Installere på Mac (Apple Silicon)

Du trenger Python 3.10, som LivePortrait er testet med. Har du Homebrew, installerer du den slik:

```bash
brew install python@3.10 ffmpeg
```

Pakk ut zip-filen til `~/Prosjekter/avatar/LivePortrait`, og gå inn i mappen:

```bash
cd ~/Prosjekter/avatar/LivePortrait
```

Lag et eget Python-miljø for prosjektet, og installer det som trengs:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements_macOS.txt
```

Neste gang du åpner Terminal, trenger du bare `cd ~/Prosjekter/avatar/LivePortrait` og `source .venv/bin/activate`.

Last ned LivePortrait-vektene (bare menneske-modusen, uten InsightFace):

```bash
pip install -U "huggingface_hub[cli]"
hf download KlingTeam/LivePortrait --local-dir pretrained_weights --include "liveportrait/*"
```

### Oppdatere fra forrige zip-fil

Har du allerede installert forrige versjon, pakker du ut den nye zip-filen oppå den gamle mappen
(behold `pretrained_weights` og `.venv`). Kjør så, med miljøet aktivert:

```bash
pip install -r requirements_macOS.txt
```

## Kjøre

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python inference.py
```

Resultatet havner i `animations/`. Bruk eget bilde og egen styrevideo:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python inference.py -s mitt_bilde.jpg -d assets/examples/driving/d0.mp4
```

Nettgrensesnitt:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python app.py
```

## Raskere på Mac

Tre ting er gjort for at LivePortrait skal gå raskere på Apple Silicon:

1. **Egen 3D-`grid_sample`** (`src/modules/grid_sample_3d.py`). PyTorch mangler denne operasjonen
   for Apple-GPU-en, så den gikk via prosessoren for hvert bilde. Den nye versjonen kjører på GPU-en
   og gir nøyaktig samme resultat. Den brukes automatisk på Mac.
2. **Ingen 22-dobbel kopiering** av ansiktsvolumet i `dense_motion.py`. Samme resultat, mindre
   minne og mindre arbeid. Brukes alltid.
3. **Valgfritt: float16 eller Core ML** for de tunge modellene. Disse må slås på selv, fordi
   gevinsten og kvaliteten må måles på din maskin.

### Steg 1: Mål hva som er raskest på din Mac

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python benchmark_speed.py
```

Skriptet tester ulike innstillinger, sjekker at bildet blir likt, og skriver til slutt hvilke valg du
bør bruke med `inference.py`. Send gjerne hele utskriften til Claude.

### Steg 2 (valgfritt): Lag Core ML-modellene

Core ML kan bruke både GPU-en og Neural Engine. Modellene lages én gang (tar under ett minutt) og
havner i `pretrained_weights/coreml/`:

```bash
python export_coreml.py
```

Kjør deretter `benchmark_speed.py` på nytt, så kommer Core ML med i sammenligningen.

### Steg 3: Bruk de raskeste valgene

Eksempel med Core ML:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python inference.py -s mitt_bilde.jpg -d assets/examples/driving/d0.mp4 --flag_use_coreml
```

Eksempel med float16 på GPU-en:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python inference.py -s mitt_bilde.jpg -d assets/examples/driving/d0.mp4 --flag_mps_half
```

Andre tips som sparer tid:
- **Gjenbruk bevegelsene:** Første gang du bruker en styrevideo, lagres bevegelsene i en `.pkl`-fil ved
  siden av videoen. Bruk den neste gang (`-d assets/examples/driving/d0.pkl`), så slipper du å
  analysere videoen på nytt.
- **Hopp over innliming** med `--no_flag_pasteback` hvis du bare trenger selve ansiktsutsnittet
  (512×512). Det sparer arbeid på store bilder.

## Testet

Ansiktsdeteksjonen er testet på eksempelbildene i `assets/examples/source`. MediaPipe fant alle
menneskeansiktene, og utsnittet ble nesten identisk med InsightFace-versjonen (median avvik:
0,7 % i plassering, 0,4 % i størrelse og 0,5° i vinkel). Hele animasjonen er kjørt på CPU i
skymiljøet (Linux) og fungerer.

Hastighetsendringene er testet slik i skymiljøet (Linux, uten Apple-maskinvare):
- Den nye `grid_sample` og den omskrevne `dense_motion.py` gir samme resultat som originalen
  (avvik 0 og under 0,000001).
- Core ML-modellene konverteres uten feil, men de kan bare *kjøres* på macOS. Kvalitet og hastighet
  på Mac måles med `benchmark_speed.py`.
- Float16 på Apple-GPU-en er ikke testet, fordi den ikke finnes i skymiljøet.

## Kjente begrensninger

- MediaPipe er laget for ansikter som fyller en god del av bildet (nærbilder, portretter). Veldig
  små ansikter i store bilder kan bli oversett. Beskjær bildet om det skjer.
- Utsnittet rundt ansiktet kan bli litt annerledes enn med InsightFace. Juster med
  `--scale`, `--vx_ratio` og `--vy_ratio` om du vil ha mer eller mindre av hodet med.
- Uten optimaliseringene er LivePortrait omtrent 20 ganger tregere på Mac enn på et RTX 4090.
  Hvor mye de nye valgene hjelper, viser `benchmark_speed.py`.
