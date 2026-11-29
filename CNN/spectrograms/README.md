# Spectrogram CNN Classifier

This project trains a CNN to classify spectrogram images into three classes:

- LTE
- WIFI
- Bluetooth

## Dataset layout

Place your spectrogram images in a directory like this:

```text
data/
  LTE/
    img1.png
    img2.png
  WIFI/
    img1.png
  Bluetooth/
    img1.png
```

All images inside `data/` are treated as a labeled dataset, where each folder name is the class label.

## Setup

Create a virtual environment and install dependencies:

```bash
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you want native GPU training on Windows, use Python 3.10 in the virtual environment and install the matching NVIDIA CUDA 11.2 and cuDNN 8.1 runtime stack. TensorFlow 2.10.1 is the last TensorFlow release with native Windows GPU support.

## Train

```bash
python src/train.py --data_dir data --model_out models/spectrogram_cnn.keras
```

Useful options:

- `--img_size 128 128`
- `--batch_size 32`
- `--epochs 25`
- `--validation_split 0.2`

The script also saves class names next to the model as `models/spectrogram_cnn.classes.json`.
When a GPU is available inside the virtual environment, the training script prints the detected device and TensorFlow will use it automatically.

## Predict a single image

```bash
python src/predict.py --model_path models/spectrogram_cnn.keras --class_names_path models/spectrogram_cnn.classes.json --image_path path/to/spectrogram.png
```

## Build spectrograms from ADALM Pluto

If you have raw I/Q samples from an ADALM Pluto, you can turn them into training images with:

```bash
python src/pluto_spectrograms.py --class_name LTE --capture_count 50 --output_dir data
```

For live capture, the script uses `pyadi-iio` and expects the Pluto device to be reachable at `ip:192.168.2.1` by default. You can change the center frequency, sample rate, gain, FFT size, and image size from the command line.

If you already saved a capture as a complex `.npy` file, you can convert it without live hardware:

```bash
python src/pluto_spectrograms.py --class_name WIFI --iq_input captures/wifi.npy --output_dir data
```

You can also regenerate spectrograms from a dataset CSV that stores one capture per row, together with the I/Q payload and the capture parameters needed later:

```bash
python src/pluto_spectrograms.py --dataset_csv data/dataset_bluetooth.csv --output_dir src/data
```

Bluetooth captures are written into `src/data/bluetooth/<frequency>/`, for example `src/data/bluetooth/2.412GHz/`. LTE and Wi-Fi keep using their class folders.

## Select the best spectrograms

To keep the top 285 spectrograms per class, enhance them lightly, and split them into train/validation/test:

```bash
python src/data_engineer.py --data_dir src/data --out_dir src/data/clean --manifests_dir src/data/manifests --top_per_class 285 --enhance
```

This creates a cleaned balanced dataset under `src/data/clean/` and writes the split manifests into `src/data/manifests/`.

## Record channel sweeps

If you want one script per protocol, use the Python entrypoints in `src/`:

```bash
python src/record_wifi.py
python src/record_bluetooth.py
python src/record_lte.py
```

Wi-Fi uses the 2.4 GHz channel centers, Bluetooth uses the 79 1 MHz channels from 2402 MHz to 2480 MHz, and LTE uses a frequency sweep because LTE channelization depends on the band and region. If you know the exact LTE EARFCN list for your band, pass it with `--frequencies_hz` or `--frequency_file` to `src/pluto_channel_recorder.py`.

The recorder now saves all captures into one dataset file per protocol: `data/dataset_lte.csv`, `data/dataset_wifi.csv`, and `data/dataset_bluetooth.csv`. Each row stores the I/Q samples plus the capture metadata needed to rebuild spectrograms later.

## Notes

- If your spectrograms are grayscale, the loader converts them to RGB internally so the CNN input shape stays consistent.
- Start with a small image size and adjust if your spectrogram details are very fine.
