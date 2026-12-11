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
- `requirements_base.txt`: `mediapipe` er lagt til.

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

Last ned LivePortrait-vektene (uten InsightFace):

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download KlingTeam/LivePortrait --local-dir pretrained_weights --exclude "*.git*" "README.md" "docs" "insightface/*"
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

## Testet

Ansiktsdeteksjonen er testet på eksempelbildene i `assets/examples/source`. MediaPipe fant alle
menneskeansiktene, og utsnittet ble nesten identisk med InsightFace-versjonen (median avvik:
0,7 % i plassering, 0,4 % i størrelse og 0,5° i vinkel). Hele animasjonen er ikke kjørt ennå,
fordi modellvektene ikke kunne lastes ned i miljøet der endringen ble laget.

## Kjente begrensninger

- MediaPipe er laget for ansikter som fyller en god del av bildet (nærbilder, portretter). Veldig
  små ansikter i store bilder kan bli oversett. Beskjær bildet om det skjer.
- Utsnittet rundt ansiktet kan bli litt annerledes enn med InsightFace. Juster med
  `--scale`, `--vx_ratio` og `--vy_ratio` om du vil ha mer eller mindre av hodet med.
- På Mac er LivePortrait omtrent 20 ganger tregere enn på et RTX 4090, så det er ikke sanntid.
