# raccoon diffusion

a tiny DDPM that makes 64×64 raccoons, seeded by your git commit history. trains in well under an hour on one GPU.

<p align="center">
  <img src="assets/banner.png" alt="generated raccoon" width="384"/>
</p>

~8M-parameter U-Net, cosine β-schedule, DDIM sampling (50 steps), EMA weights, mixed precision on CUDA. same seed, same raccoon.

## learning to draw raccoons

same noise seed every epoch, only the network changes:

<p align="center">
  <img src="assets/sample_evolution.gif" alt="sample evolution across epochs" width="512"/>
</p>

![evolution strip](assets/sample_evolution.png)

one fixed noise tensor denoised with DDIM:

<p align="center">
  <img src="assets/denoising.gif" alt="DDIM denoising trajectory" width="640"/>
</p>

loss over ~7,600 steps:

![training loss](assets/loss_curve.png)

64 raccoons from the EMA model, one seed each:

<p align="center">
  <img src="assets/sample_grid.png" alt="sample grid" width="768"/>
</p>

## training data

684 raccoon photos from DuckDuckGo image search, center-cropped to 64×64. some logos and illustrations got in (see the corners), but it's mostly real raccoons.

<p align="center">
  <img src="assets/dataset_preview.png" alt="dataset preview" width="512"/>
</p>

## running it

```bash
pip install -r requirements.txt

python prepare_data.py --download --num_images 800    # scrape a dataset into ./raccoon_data
python train.py --data_dir ./raccoon_data --epochs 400 --batch_size 64   # ~25 min on an RTX 4080
python visualize.py           # the images in this README
python generate_raccoon.py    # one raccoon seeded by your git history -> raccoon.png
```

to use your own photos instead of scraping, `python prepare_data.py --source_dir ./my_raccoons`. `python prepare_data.py --verify` counts what's in the dataset.

training flags worth knowing:

| flag | default | |
|---|---|---|
| `--epochs` | 300 | |
| `--batch_size` | 64 | drop to 32 if you run out of memory |
| `--lr` | 2e-4 | AdamW, cosine decay |
| `--schedule` | cosine | or `linear` |
| `--sample_every` | 1 | save a sample grid every N epochs (the evolution gif uses these) |
| `--ema_decay` | 0.9995 | cap on the EMA decay |
| `--resume` | | checkpoint to resume from |

## the seed

`generate_raccoon.py` takes every commit SHA from `git log --all`, appends today's date, hashes it to a 32-bit int and samples with that seed. new commit or new day, new raccoon. in CI it uses the GitHub API instead (`GITHUB_USERNAME`, `GITHUB_TOKEN`).

## interactive demos

for the blog post. these build standalone HTML viewers into `assets/interactive/` (gitignored): a DDIM step scrubber, an epoch slider, a seed grid, slerp between two seeds, and `inference.html`, which runs the model in the browser with onnxruntime-web.

```bash
python build_interactive.py
python export_onnx.py         # raccoon_unet.onnx for inference.html
```

MIT
