# Bilateral Late Fusion

This project predicts cardiovascular risk from a paired left/right retinal upload plus only two clinical fields: `age` and `gender`. The JSON metadata contains CIMT (`thickness`), but the training and inference pipeline intentionally ignore it.

## Dataset Source

- Clinical metadata: `data\processed\clinical_data.json`
- Fundus image folder: `data\processed\images`

The project first uses the local dataset copy inside this folder. If that copy is missing, it falls back to the original Downloads path.

You can override those paths with:

- `CARDIO_JSON_PATH`
- `CARDIO_IMAGE_DIR`

## Workflow

1. Install dependencies:

```powershell
pip install -r requirements.txt
```

2. Prepare bilateral patient CSVs and train/val/test splits:

```powershell
python src/data_prep.py
```

By default this uses the full dataset. To apply automatic image-quality filtering, run:

```powershell
python src/data_prep.py --quality-filter
```

3. Train the EfficientNet-B3 bilateral fusion model:

```powershell
python src/train.py
```

4. Start the Flask app:

```powershell
python frontend/app.py
```

Or on Windows, just double-click:

```text
Open BilatFusion Website.bat
```

## Notes

- The model is trained against the dataset's binary high-risk label, then the website turns prediction confidence into three risk bands:
  - Low: below 35%
  - Medium: 35% to 64.9%
  - High: 65% and above
- Grad-CAM is generated for both left and right eyes.
- The UI auto-fills age and gender when uploaded filenames match a patient in the dataset.
- The one-click launcher opens the browser and starts the local Flask server if it is not already running.
