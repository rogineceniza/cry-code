# PhilCry

PhilCry is an infant cry classification project with a laptop training pipeline and a Raspberry Pi 5 inference app. The classifier predicts one of five cry categories from a five-second audio window:

- Hungry
- Sleepy
- Burping
- Discomfort
- Belly pain

The Pi app captures audio, optionally checks whether it sounds cry-like, runs the classifier, and displays the result on an ILI9341 TFT when one is connected. The captured audio buffer is held in memory for inference and discarded after each cycle; application code does not save cry recordings or prediction history.

## Repository layout

```text
deepinfant/
├── cnn14/       # preprocessing, training, evaluation, and ONNX export
├── rpi5/        # live Raspberry Pi inference app and hardware setup
├── scripts/     # data collection, augmentation, and training helpers
├── run_pipeline.py
├── requirements_laptop.txt
└── requirements_laptop_no_torch.txt
```

Training data and generated artifacts are not included in this repository. The pipeline creates data, checkpoints, and exports under `deepinfant/data/`, `deepinfant/checkpoints/`, and `deepinfant/export/`.

## Train and export on a laptop

Use Python 3.12 for the pinned PyTorch dependencies. From the repository root:

```bash
cd deepinfant
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_laptop.txt
```

On Windows, activate with `.venv\Scripts\activate` instead. The Legion 5 CUDA setup scripts are in `deepinfant/scripts/` if you want to use the NVIDIA GPU.

Place WAV recordings in the expected raw-data folders before training:

```text
deepinfant/data/raw/
├── donate_a_cry/
│   ├── hungry/
│   ├── sleepy/
│   ├── burping/
│   ├── discomfort/
│   └── belly_pain/
└── filipino_cries/
    ├── hungry/
    ├── sleepy/
    ├── burping/
    ├── discomfort/
    └── belly_pain/
```

Class folder names can have suffixes such as `Hungry_clips`; preprocessing maps recognized folder-name prefixes to the five labels. Organize Filipino recordings the same way, including when the class folders are nested under source folders. The scripts `scripts/collect_filipino_data.py` and `scripts/download_kaggle_corpus.py` can help prepare data.

Run the full pipeline from `deepinfant/`:

```bash
./scripts/run_full_stack.sh
```

This preprocesses recordings, creates splits and balanced embeddings, trains the model, evaluates it, runs the domain/age study, exports ONNX, and copies deployment files into `rpi5/`. This can take a long time and needs sufficient disk space for processed audio and checkpoints.

You can also run the entry point directly:

```bash
python run_pipeline.py
```

Training, evaluation, and export scripts can also be run individually from `deepinfant/cnn14/`. Their paths and model/training settings are centralized in `cnn14/config.py`.

## Run inference on a Raspberry Pi 5

Copy `deepinfant/rpi5/` and the exported model files to the Pi. The deployment expects `philcry_final.onnx`; the optional Stage 1 cry gate uses `panns_stage1_baby_so_gate.onnx`. Export normally copies these files into the local `rpi5/` directory. If you only have the five-class model, the Stage 1 gate can be disabled in `rpi5/config.py`.

On the Pi, from the copied `rpi5/` directory:

```bash
bash setup_pi_venv.sh
source .venv/bin/activate
python main.py
```

To select a different classifier model:

```bash
python main.py --onnx philcry_phase2.onnx
```

The app supports ALSA audio capture and an optional ILI9341 SPI display. Microphone and display wiring, voice HAT troubleshooting, Wi-Fi setup, and boot-time systemd service instructions are documented in [`deepinfant/rpi5/host_setup/README.md`](deepinfant/rpi5/host_setup/README.md). Hardware is not required for laptop training.

## Notes

- Audio is normalized to mono, 16 kHz, five-second clips for the model.
- The five-class model is a fine-tuned PANNs CNN14 classifier; ONNX Runtime is used for Pi inference.
- On the Pi, each inference window is processed in memory and released after the cycle. Console output may be retained by systemd's journal depending on the host configuration.
- This is a classification project and is not a substitute for medical assessment.
