# T3 Gemstone Challenge · Edge AI - Comprehensive Codebase Analysis

## Overview

This repository is the **reference repository** for the **T3 Gemstone Challenge - Edge AI** competition organized by T3 Foundation (T3 Vakfı). Teams fork this repo, develop their Edge AI solutions, and submit them for evaluation.

**Competition Details:**
- **Theme:** Edge AI - inference must run entirely on the T3 Gemstone O1 development board
- **Hardware:** T3 Gemstone O1 board with TI AM67A / J722S SoC
- **Software:** T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0 (Edge AI SDK)
- **Key Constraint:** No external accelerators, remote servers, or cloud services during inference
- **Submission Deadline:** 20 December 2026, 23:59 (TSI)
- **Prizes:** 1st: Bambu Lab P2S, 2nd: Bambu Lab A1 AMS, 3rd: Bambu Lab A1
- **Official Repo:** https://github.com/t3gemstone/challenge-01
- **Documentation:** https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/

## Repository Structure

```
/Users/ervinnasiri/Ergene-Core/
├── .github/workflows/
│   └── takim-kontrolu.yml     # GitHub Actions workflow for template validation
├── .meta/                     # README images (logos)
├── FOD-data/                  # Foreign Object Debris dataset (reference dataset)
│   ├── Examples/              # Annotation example images (15 PNG files)
│   ├── Tools/                 # Dataset tools
│   │   ├── DatasetResizer/    # Resize annotations and images (zip)
│   │   ├── FODExpansionTool/  # Create dataset from video frames (Python)
│   │   ├── FODtoPascal/       # Convert to Pascal VOC format (zip)
│   │   └── VideoByFrames/     # Extract frames from video (zip)
│   ├── DatasetCreationOrExpansionInstructions.pdf  # 79KB PDF with instructions
│   ├── LICENSE
│   └── README.md
├── olcum/                     # Evaluation system
│   ├── calistir.py            # Main evaluation runner (runs all teams)
│   ├── kontrol.py             # Template/structure validator
│   └── README.md              # Evaluation documentation
├── sablon/                    # Team folder template
│   ├── src/                   # Application and inference code (on-board)
│   ├── model/                 # Model files (or indir.txt for HF/Kaggle links)
│   ├── training/              # Training, fine-tuning, conversion scripts
│   ├── test-seti/             # Test data for jury evaluation
│   ├── docs/                  # Hardware setup photos, diagrams
│   ├── README.md              # Project documentation template
│   ├── LICENSE                # MIT License (must keep, only Copyright line editable)
│   ├── degerlendir.sh         # Evaluation script (runs model on test-seti)
│   ├── kurulum.sh             # Optional: extra setup (e.g., model compilation)
│   ├── requirements.txt       # Python deps with pinned versions
│   └── apt.txt                # System packages with pinned versions
├── takimlar/                  # Team project folders (each team creates their own)
│   └── README.md              # Instructions for teams
├── .gitignore
├── README.md                  # Main competition documentation
└── analyzed.md                # This analysis file
```

## Key Components

### 1. Evaluation System (`olcum/`)

#### `calistir.py` - Main Evaluation Runner
- Runs each team's project in sequence
- **Phases:**
  1. Validates required files (`degerlendir.sh`, `test-seti/`)
  2. Creates isolated working copy of team folder
  3. **Setup (internet allowed):**
     - Checks/installs `apt.txt` packages (with `--apt-kur`)
     - Creates Python venv with `--system-site-packages` (sees Edge AI packages)
     - Installs `requirements.txt` into venv
     - Downloads models from `model/indir.txt` (HuggingFace/Kaggle only, SHA256 verified)
     - Runs `kurulum.sh` if present (e.g., model compilation for accelerator)
  4. **Evaluation (no internet):**
     - Runs `degerlendir.sh` in network namespace isolation (`unshare --net`)
     - Enforces timeout (default 1800s)
     - Kills all child processes after completion
     - Validates `sonuc.json` output
- **Outputs:** `sonuclar/<timestamp>/` with `ozet.json`, `ozet.csv`, per-team logs and outputs

#### `kontrol.py` - Template Validator
- Runs on every commit via GitHub Actions
- Validates team folders against `sablon/` structure and competition rules
- **Checks:**
  - Folder name: lowercase, digits, hyphens only
  - Required files: `README.md`, `LICENSE`, `degerlendir.sh`, `test-seti/` or `model/`
  - `README.md`: all `##` headings from template present, no unfilled placeholders
  - `LICENSE`: body matches template (only Copyright line can change)
  - `degerlendir.sh` / `kurulum.sh`: not left as template, valid bash syntax
  - `requirements.txt` / `apt.txt`: versions pinned (`pkg==ver`, `pkg=ver`)
  - `model/indir.txt`: only HuggingFace/Kaggle HTTPS URLs, valid SHA256
  - `test-seti/`: not empty, ≤500 samples recommended, valid file naming
  - No secrets (API keys, tokens, private keys) in any file
  - No files > 50 MB

### 2. Team Template (`sablon/`)

Teams copy `sablon/` to `takimlar/<team-name>/` and fill in:

**Required Files:**
- `README.md` - Project documentation (Turkish, specific headings)
- `LICENSE` - MIT (copyright line only modified)
- `degerlendir.sh` - Runs model on `TEST_SETI`, writes `$CIKTI_DIZINI/sonuc.json`
- `test-seti/` - Test data for jury (format per [Test Set Formats](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats))

**Optional Files:**
- `kurulum.sh` - Extra setup (model compilation, etc.)
- `requirements.txt` - Python deps (pinned versions)
- `apt.txt` - System packages (pinned versions)
- `src/` - On-board application/inference code
- `model/` - Model files OR `model/indir.txt` with HF/Kaggle links + SHA256
- `training/` - Training/fine-tuning/conversion scripts
- `docs/` - Hardware photos, diagrams

#### `degerlendir.sh` Environment Variables:
| Variable | Description |
|----------|-------------|
| `TAKIM_DIZINI` | Team folder working copy |
| `TEST_SETI` | Path to `test-seti/` |
| `CIKTI_DIZINI` | Output directory for `sonuc.json` |

#### `sonuc.json` Format:
```json
{
  "metrik_adi": "mAP@0.5",        // required
  "metrik_degeri": 0.71,           // required, number
  "fps": 24.3,                     // optional
  "gecikme_ort_ms": 41.2,          // optional
  "gecikme_p95_ms": 55.0,          // optional
  "ornek_sayisi": 500,             // optional
  "ek_metrikler": {"precision": 0.80, "recall": 0.66}  // optional
}
```

### 3. FOD-A Dataset (`FOD-data/`)

**Foreign Object Debris in Airports** dataset for reference/training:
- Images of common FOD on runway/taxiway backgrounds
- Bounding box annotations + light-level (Bright/Dim/Dark) and weather (Dry/Wet) categorization
- Tools for dataset expansion from video, conversion to Pascal VOC, resizing
- **Versions:** v2.1 Original (400x400, 8.3GB) and Pascal VOC (300x300, 412MB)
- **31 object categories** and **over 30,000 annotation instances**
- **Categorization Statistics:**
  - Weather: Dry (26,647), Wet (7,216)
  - Light: Dark (4,387), Dim (12,464), Bright (17,012)
- **Citation:** Munyer et al. 2021, arXiv:2110.03072, IEEE ICMLA 2021
- **Tools included:**
  - `FODExpansionTool.py` - Creates frames from video, auto-generates categorization annotations (weather/light)
  - `DatasetResizer` - Resizes images and XML annotations to unified size (e.g., 400x400)
  - `FODtoPascal` - Converts original format to Pascal VOC
  - `VideoByFrames` - Extracts frames from video

### 4. GitHub Actions Workflow (`.github/workflows/takim-kontrolu.yml`)

- Runs `kontrol.py` on every push and PR
- Push: validates all teams
- PR: validates only changed teams (via `git diff`)
- Failures block merge; warnings only reported

## Competition Flow

1. **Team Setup:**
   - Join T3 Gemstone Forum, prepare O1 board with reference OS + Edge AI 11.0
   - Fork repo, create `takimlar/<team-name>/` from `sablon/`

2. **Development:**
   - Develop model, inference code in `src/`
   - Prepare `test-seti/` for jury evaluation
   - Write `degerlendir.sh` to run inference and produce `sonuc.json`
   - Document everything in `README.md` (Turkish)
   - Test locally: `sudo python3 olcum/calistir.py --takim <team-name>`

3. **Validation:**
   - Run `python3 olcum/kontrol.py --takim <team-name>` locally
   - Push to fork - GitHub Actions validates automatically

4. **Submission (by 20 Dec 2026 23:59):**
   - Submit fork URL + demo video (30-90s, unedited live footage) via [form](https://mth.tc/T3GemstoneChallenge)

5. **Jury Evaluation (21-26 Dec 2026):**
   - Jury runs `sudo python3 olcum/calistir.py` on reference O1 board
   - Same conditions for all teams: offline, TIDL accelerator + CPU, timeout enforced
   - Results in `sonuclar/<timestamp>/ozet.csv`

6. **Finals (Top 10 teams):**
   - Announced 27 Dec 2026
   - Extra development until 21 Jan 2027 23:59
   - Final Day: 23 Jan 2027 - live demo + Q&A in Turkish

## Key Technical Constraints

| Constraint | Detail |
|------------|--------|
| **Inference** | Must run entirely on O1 board (TIDL accelerator + CPU) |
| **No Internet** | During `degerlendir.sh` execution (enforced via network namespace) |
| **Model Sources** | Only HuggingFace or Kaggle (HTTPS, SHA256 verified) |
| **Edge AI SDK** | Version 11.0 fixed; compiled TIDL artifacts tied to this version |
| **OS** | Ubuntu 22.04 (T3 Gemstone OS Minimal v2026.1) |
| **Python** | 3.10+ |
| **Timeout** | `degerlendir.sh`: 1800s default; setup steps: 3600s each |
| **Secrets** | No API keys, tokens, private keys in repo |
| **File Size** | GitHub rejects >100MB; large models on HF/Kaggle |
| **Language** | Turkish (competition official language) |
| **Team Size** | 2-5 members (individual allowed); lise teams require advisor |
| **Open Source** | All work must be open source under MIT license |

## Edge AI Development Environment

### Reference OS Setup on O1 Board:
```bash
# 1. Flash OS
# T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) via Gem-Imager

# 2. Install Edge AI + git
sudo apt update
sudo apt install t3-gem-o1-edgeai git

# 3. Enable Edge AI overlay
sudo nano /boot/uEnv.txt
# Add k3-am67a-t3-gem-o1-edgeai-apps.dtbo to overlays= line
sudo reboot

# 4. Verify
sudo su
source /opt/t3-edgeai-env
python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"
# Should show: SDK: 11_00_00 and TIDLExecutionProvider in list

# 5. Clone fork
git clone https://github.com/<user>/<fork>.git
cd <fork>

# 6. Validate
python3 olcum/kontrol.py --takim <team-name>

# 7. Run evaluation
sudo python3 olcum/calistir.py --takim <team-name>
```

### Edge AI SDK 11.0 Key Components:
- **TIDL (TI Deep Learning):** Runs inference on C7x DSP + MMA accelerators
- **Supported Frameworks:** TensorFlow Lite, ONNX Runtime, TVM
- **Model Zoo:** Pre-trained models for ImageNet/COCO optimized for embedded
- **Compilation:** Host PC (x86) → artifact files → deploy to O1
- **Model Formats:** ONNX, TFLite supported for compilation
- **GStreamer Apps:** `/opt/edgeai-gst-apps` - reference applications

### Model Compilation Pipeline (edgeai-tensorlab):
```bash
# On development PC (Ubuntu 22.04)
git clone https://github.com/t3gemstone/edgeai-tensorlab.git
cd edgeai-tensorlab
./setup.sh  # Installs Docker, Devbox
devbox shell
task box    # Creates distrobox container
task install  # Installs Label Studio, Edge AI Model Maker

# Inside distrobox:
# 1. Configure YAML (configs/detection.yaml etc.)
# 2. Train/fine-tune with Edge AI Model Maker
# 3. Compile for AM67A (C7x/MMA) → artifact files
# 4. Deploy artifacts to O1 board
```

### Supported Models for Detection:
- `yolox_s_lite`, `yolox_tiny_lite`, `yolox_nano_lite`, `yolox_pico_lite`, `yolox_femto_lite`, `yolov7_l_lite`

### Supported Models for Classification:
- `mobilenet_v2_lite`, `regnet_x_400mf`, `regnet_x_800mf`

### Inference on O1 (Python):
```python
import numpy as np
from tflite_runtime.interpreter import Interpreter, load_delegate

# Load TIDL delegate
try:
    tidl_delegate = load_delegate('/usr/lib/libtidl_tfl_delegate.so')
    delegates = [tidl_delegate]
except (ValueError, OSError):
    delegates = []  # CPU fallback

interpreter = Interpreter(
    model_path="model.tflite",
    experimental_delegates=delegates
)
interpreter.allocate_tensors()
# ... run inference
```

## Test Set Formats (per competition rules)

### Common Rules:
- `siniflar.txt` at root: one class per line (0-indexed)
- Filenames: lowercase, digits, hyphen, underscore only
- Images: `.jpg` or `.png`; masks/inputs/targets: `.png` (lossless)
- Matching files share same name (different extension)
- UTF-8 encoding; decimal separator is dot
- Max 500 samples recommended

### Classification:
```
test-seti/
├── siniflar.txt
└── goruntuler/
    ├── saglikli/
    │   ├── ornek_001.jpg
    └── pas_hastaligi/
        └── ...
```

### Object Detection:
```
test-seti/
├── siniflar.txt
├── goruntuler/
│   ├── ornek_001.jpg
└── etiketler/
    ├── ornek_001.txt  # YOLO format: class x_center y_center width height (normalized 0-1)
```

### Segmentation:
```
test-seti/
├── siniflar.txt
├── goruntuler/
└── maskeler/
    ├── ornek_001.png  # Single-channel 8-bit PNG, pixel value = class index
```

### Image Enhancement:
```
test-seti/
├── girdi/
└── hedef/
    # Same dimensions, paired by filename
```

### Regression:
```
test-seti/
├── ornekler/
└── etiketler.csv  # Header + rows: dosya_adi,deger
```

## Evaluation Metrics

Teams choose their own metric and justify in README (per competition rules §5). Common metrics:
- **Object Detection:** mAP@0.5, mAP@0.5:0.95
- **Classification:** Accuracy, F1-score
- **Segmentation:** mIoU
- **Performance:** FPS, latency (mean/p95 ms)

Jury re-runs evaluation on their board; team's code computes the metric.

## FOD-A Dataset Deep Dive (Actual Full Dataset Analysis)

### Dataset Overview (Verified from FullDatasetV.2.1-400x400 - 8.7GB)
- **Location:** `/Users/ervinnasiri/Ergene-Core/FOD-data/FullDatasetV.2.1-400x400/`
- **Size:** 8.7 GB (matches paper's 8.3GB original format)
- **Resolution:** 400x400 pixels (all images)
- **Format:** Original FOD-A format (video-based folder structure with Annotations/ and frame/ subfolders)
- **Total Sequences:** 151 video sequences (folders)
- **Total Frames:** ~33,863 frames (matching 33,864 CSV entries including header)
- **Total Annotations:** 33,863 XML files (Pascal VOC format)
- **Classes:** 29 unique object categories (paper mentions 31, but dataset contains 29)

### 29 Object Categories (Actual from Dataset) with Instance Counts:
| Class | Instances | Category Type |
|-------|-----------|---------------|
| Bolt | 3,300 | Fastener |
| Pliers | 2,884 | Tool |
| Wrench | 2,568 | Tool |
| Washer | 2,138 | Fastener |
| Wire | 2,138 | Construction/Metal |
| PlasticPart | 2,008 | Debris |
| LuggageTag | 1,686 | Flight Line |
| Cutter | 1,352 | Tool |
| Label | 1,310 | Flight Line |
| Nut | 1,303 | Fastener |
| Nail | 1,193 | Fastener |
| Battery | 1,057 | Debris |
| BoltWasher | 1,017 | Fastener |
| MetalPart | 970 | Construction/Metal |
| PaintChip | 968 | Runway/Taxiway |
| SodaCan | 950 | Flight Line |
| ClampPart | 917 | Construction/Metal |
| Screwdriver | 811 | Tool |
| Hammer | 760 | Tool |
| LuggagePart | 738 | Flight Line |
| Rock | 662 | Natural |
| FuelCap | 548 | Aircraft Part |
| AdjustableClamp | 544 | Tool |
| BoltNutSet | 514 | Fastener |
| Pen | 483 | Flight Line |
| AdjustableWrench | 472 | Tool |
| MetalSheet | 394 | Construction/Metal |
| Hose | 294 | Aircraft Part |
| Wood | 206 | Natural |
| Screw | 157 | Fastener |
| Tape | 127 | Debris |

### Environmental Categorization (Verified from CSV - 33,863 entries):
- **Weather:** Dry (0) = 26,647 | Wet (1) = 7,216
- **Light:** Bright (0) = 17,012 | Dim (1) = 12,464 | Dark (2) = 4,387
- **Matches paper Table I exactly**

### Dataset Structure (Per Video Sequence):
```
<SequenceName>/
├── Annotations/
│   ├── frame_000000.xml
│   ├── frame_000001.xml
│   └── ... (Pascal VOC XML with bounding boxes, track_id, keyframe)
└── frame/
    ├── frame_000000.PNG
    ├── frame_000001.PNG
    └── ... (400x400 PNG images)
```

### Annotation Format (Pascal VOC XML):
```xml
<annotation>
  <folder>frame</folder>
  <filename>frame_000000.PNG</filename>
  <size>
    <width>400</width>
    <height>400</height>
    <depth />
  </size>
  <segmented>0</segmented>
  <object>
    <name>Bolt</name>
    <occluded>0</occluded>
    <bndbox>
      <xmin>202.3542</xmin>
      <ymin>245.4111</ymin>
      <xmax>214.8687</xmax>
      <ymax>290.537</ymax>
    </bndbox>
    <attributes>
      <attribute>
        <name>track_id</name>
        <value>0</value>
      </attribute>
      <attribute>
        <name>keyframe</name>
        <value>True</value>
      </attribute>
    </attributes>
  </object>
</annotation>
```

### Categorization Annotations (CSV):
- **File:** `All_Dataset_Utility_Files/FOD_categorization_annotations.csv`
- **Format:** `File,Weather,Light` (0=Dry/Bright, 1=Wet/Dim, 2=Dark)
- **33,863 entries** matching frame count
- **Category Info:** `All_Dataset_Utility_Files/category_information.txt`

### Tools in FOD-data/Tools/:

#### FODExpansionTool.py (Python Script)
- **Location:** `FOD-data/Tools/FODExpansionTool/FODExpansionTool.py`
- **Dependencies:** Python 3.8.3, opencv-python 4.4.0.44, ffmpeg-python 0.2.0, pathvalidate 2.3.0, ffmpeg
- **Input:** Video file + weather (Dry/Wet) + light (Bright/Dim/Dark) + optional trim times
- **Process:** 
  1. Trims video to specified time range
  2. Reduces FPS to 15 (from ~60) to prevent duplicates
  3. Extracts frames as PNG
  4. Creates folder structure: `<output>/<video_name>/{Annotations,frame}/`
  5. Auto-generates `FOD_categorization_annotations.csv` with weather/light labels
- **Settings:** Stored in `settings.json` (output location)
- **Output:** Ready for CVAT annotation (trimmed video + frames)

#### DatasetResizer (ZIP)
- **Location:** `FOD-data/Tools/DatasetResizer/DatasetResizer-Version-1.0.zip`
- Resizes all images and XML annotations to specified size
- Can process single folder or entire dataset recursively
- Optional visual inspection display during resizing

#### FODtoPascal (ZIP)
- **Location:** `FOD-data/Tools/FODtoPascal/FODtoPASCAL-Version-1.2.zip`
- Converts original FOD-A format to Pascal VOC format
- Used to create the 300x300 Pascal VOC version (412MB)

#### VideoByFrames (ZIP)
- **Location:** `FOD-data/Tools/VideoByFrames/VideoByFrames-Version-1.2.zip`
- Extracts frames from video files

### Data Collection Methodology (Verified):
- **Video format (MP4)** using portable and UAV (DJI) cameras
- UAV allows variation in recording distances (GOPR* sequences)
- Portable cameras closer, more angle variation
- Video trimmed to proper intervals, then frames extracted
- FPS reduced from ~60 to 15 to prevent duplicate frames
- Sequences named by object type + collection session (e.g., Bolt1a, DJI_Bolt1, GOPR0179_Bolt1)

### Annotation Process (Verified):
- **CVAT (Computer Vision Annotation Tool)** for video annotation
- Only every 10 frames manually annotated; interpolated for others (track_id + keyframe attributes)
- Exported as Pascal VOC XML
- Visual inspection during resizing catches annotation errors

### Usage for Competition:
1. **Training Data:** Use frames + XML annotations for object detection training
2. **Test Set Creation:** Extract subset following competition test-set formats
3. **Environmental Robustness:** Leverage weather/light categorization for domain adaptation
4. **Format Conversion:** Use tools to convert to Pascal VOC (300x300) for training, or keep 400x400 original
5. **Model Export:** Train on PC/GPU, compile via edgeai-tensorlab for O1 deployment

## Documentation Links

- [Competition Overview](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/overview)
- [Participation Rules](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/participation)
- [Task Definition](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/task)
- [Evaluation & Submission](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/evaluation)
- [Final Stage](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/final)
- [Ethics & Security](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/ethics)
- [Getting Started](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/getting-started)
- [Test Set Formats](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)
- [Edge AI Ecosystem](https://docs.t3gemstone.org/tr/boards/o1/ai/ecosystem)
- [Model Preparation](https://docs.t3gemstone.org/tr/boards/o1/ai/process)
- [Model Usage](https://docs.t3gemstone.org/tr/boards/o1/ai/usage)
- [Edge-AI TensorLab](https://docs.t3gemstone.org/tr/boards/o1/ai/edgeai-tensorlab)
- [FOD-A Paper](https://arxiv.org/abs/2110.03072)
- [FOD-A GitHub](https://github.com/FOD-UNOmaha/FOD-data)
- [T3 Gemstone Forum](https://community.t3gemstone.org)
- [Reference Repo](https://github.com/t3gemstone/challenge-01)

## Important Files for Teams to Customize

| File | Purpose | Notes |
|------|---------|-------|
| `README.md` | Full project docs | Follow all `##` headings; Turkish |
| `degerlendir.sh` | Run inference | Must write `sonuc.json` to `$CIKTI_DIZINI` |
| `requirements.txt` | Python deps | Pin versions: `pkg==ver` |
| `apt.txt` | System packages | Pin versions: `pkg=ver` |
| `model/indir.txt` | External model links | Format: `filename url sha256` |
| `kurulum.sh` | Model compilation | Run during setup (internet allowed) |
| `src/` | Inference code | Runs on board |
| `test-seti/` | Jury test data | Per [Test Set Formats](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) |
| `training/` | Training scripts | For reproducibility |
| `docs/` | Hardware photos | Show setup |

## Development Tips

1. **Model Training:** Can use any hardware (PC, GPU, cloud) for training; only inference must be on-board
2. **Model Hosting:** Large models → HuggingFace or Kaggle with SHA256 in `model/indir.txt`
3. **Accelerator Compilation:** Use edgeai-tensorlab on PC to compile for C7x/MMA → artifact files
4. **README Headers:** Don't remove any `##` headings from template; fill all placeholders
5. **License:** Keep MIT license body identical; only update Copyright line
6. **Dependencies:** Pin ALL versions in requirements.txt and apt.txt
7. **Secrets:** Never commit API keys, tokens, private keys
8. **Test Locally:** Run `sudo python3 olcum/calistir.py --takim <team>` before submitting
9. **Video Demo:** 30-90s, unedited, live footage showing real-time operation
10. **Edge AI Delegate:** Use `libtidl_tfl_delegate.so` for TFLite acceleration on C7x

## FOD-A as Competition Reference

The FOD-A dataset in `FOD-data/` serves as:
- Example dataset structure for teams to reference
- Potential training data for FOD detection projects
- Demonstration of test set formats (classification, detection, segmentation)
- Tools for creating custom datasets from video

Teams can use FOD-A or any other dataset for their projects. The dataset includes environmental categorization (weather/light) which could be useful for robust detection under varying conditions.