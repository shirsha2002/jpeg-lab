# JPEG Lab

**Effects of Repeated JPEG Compression on Image Classification**  
A comparative study of CNNs and vision transformers by [**Shirsha Mitra**](https://github.com/shirsha2002) · Sichuan University

**[Try the interactive study](https://shirsha2002.github.io/jpeg-lab/)** &nbsp; · &nbsp; [Read the paper](report/Shirsha_Mitra_JPEG_Report.pdf) &nbsp; · &nbsp; [Download Word](https://github.com/shirsha2002/jpeg-lab/raw/main/report/Shirsha_Mitra_JPEG_Report.docx) &nbsp; · &nbsp; [Get the project ZIP](https://github.com/shirsha2002/jpeg-lab/archive/refs/heads/main.zip)

What changes when you save the same photograph as JPEG twenty times? On **1,000 photographs from 20 classes**, the biggest loss in classification accuracy happened on the first save. Whether a label stayed the same depended on both the quality setting and the image.

[![Top-1 accuracy by JPEG quality after 20 saves for ResNet-18 and DeiT-Tiny](report/accuracy.png)](https://shirsha2002.github.io/jpeg-lab/)

## What the experiment found

| Model | Reference accuracy | First save | Twentieth save | Change from save 1 to 20 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 (CNN) | 74.40% | 65.78% | 65.50% | −0.28 pp |
| DeiT-Tiny (ViT) | 74.30% | 67.88% | 67.52% | −0.36 pp |

The table averages five fixed qualities equally. The difference in later changes was −0.08 percentage points (DeiT minus ResNet), with a paired 95% interval from −0.42 to +0.26. Neither model held a clear advantage on those later saves.

At **Q10**, every image reproduced the same decoded pixels by save 5. At **Q95**, only 320 of 1,000 had settled by save 20. A heavily compressed image can stay perfectly stable while the classifier keeps making the same mistake.

| Explore | Contents |
| --- | --- |
| [Interactive image lab](https://shirsha2002.github.io/jpeg-lab/#samples) | Compare four photographs across five qualities and five save counts. |
| [Source code](src/) | JPEG encoding, model inference, analysis, tests and local photo demo. |
| [Measured results](results/) | 68,000 predictions, per-class summaries and 5,000 paired bootstrap draws for interval estimation. |
| [Figures](results/figures/) | Downloadable PNG and PDF charts. |
| [Pixel audit](report/) | Independent checks on the 5,000 compression sequences and two observed cycles. |

## Run the project

Use the [web viewer](https://shirsha2002.github.io/jpeg-lab/) without installing anything. For an offline copy, download the ZIP, extract it and open **Explore.html**. The web viewer uses recorded measurements. Personal photos are supported locally.

On Windows, install 64-bit Python 3.13 and open **Run Live Demo.cmd**. It creates an isolated environment and downloads the two checkpoints on first use. Select **Try a photo** in Image lab. The photo stays on your computer. Close the terminal to stop the server.

For a command-line setup on macOS or Linux, run the following in the extracted project directory. Package availability depends on your platform.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/demo.py --serve
```

## Contributors

[**Shirsha Mitra**](https://github.com/shirsha2002) · Individual project, Software Engineering, Sichuan University

This project was completed for New Software Technology. The [paper](report/Shirsha_Mitra_JPEG_Report.pdf) documents the methods, limitations, references and use of AI tools. The datasets, pretrained models and software libraries retain their original credits.


## One-minute classroom demo

Choose **chain saw** in Image lab. At Q10, both models get the reference right and fail on the compressed crop after 20 saves. Now switch to **Q95** and select **1 save**. Both identify the chain saw. Select **10 saves**, then **20 saves**. At the last checkpoint ResNet-18 switches to “lumbermill” while DeiT-Tiny keeps “chain saw.” The change happened somewhere between the last two measured checkpoints.

Return to the chart, select **All 1,000 images**, and compare Q10 with Q95. At Q10 the first save does most of the damage. At Q95 there is little initial loss, but 4.9% of ResNet predictions and 5.2% of DeiT predictions change between saves 1 and 20. The chain saw illustrates one possible outcome. For the comparison across images use the paired table near the bottom.

## What the measurements mean

- A CNN learns visual features with filters that move across the picture. A vision transformer represents patches and uses attention to combine information across them. Both output probabilities for 1,000 ImageNet labels.
- **Top-1 accuracy** is the percentage whose highest-scoring label matches the known answer. **Top-5** allows the answer anywhere among the five highest scores. A confidence score describes a single model prediction. It is not a measured chance of being correct on that photo.
- **Label flip** means the model changed its first choice. A flip can lose a correct answer, recover one, or switch between two wrong answers. Count all three to measure instability. Accuracy alone misses changes that cancel out.
- **Percentage points (pp)** measure subtraction between percentages. Going from 70% to 65% is a loss of 5 pp.
- **PSNR**, expressed in decibels, measures pixel similarity to the reference crop. Higher is closer. The reference would have infinite PSNR against itself, so its field is empty.
- The **reference** is the decoded and cropped source before we save it again. The supplied source files already use JPEG. This experiment measures additional compression.

## Reproduce the benchmark

Double-click **Reproduce.cmd**. Choose 1 for CPU or 2 for a supported Intel GPU. The original results stay in place. A fresh run writes to `reproduction/`. It can reuse matching checkpoints from `work/` after interruption. For a from-scratch run use the extracted ZIP in a new directory. Keep the laptop awake and plugged in for a full run.

Equivalent PowerShell commands from this folder, assuming Python 3.13 is on PATH:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-intel.txt
.\.venv\Scripts\python.exe src\run_all.py --gpu
```

For CPU-only machines use requirements.txt and omit --gpu. To verify the captured run after caching the original inputs, run `.\.venv\Scripts\python.exe src\check.py`. Verification reads the source image cache. A separate CPU pass can be requested with --replay. On a fresh machine the reproduction script automatically downloads the verified inputs, performs both passes and checks the new data. The demo uses PyTorch on CPU. Near ties can differ across systems or libraries.

## Experimental design

The manifest lists 1,000 original ILSVRC2012 validation filenames, 50 per class, selected across both repartitioned folders of the fast.ai 320-pixel archives. The original validation filename is the selection rule. Labels come from the synset folder mapped to the ImageNet index. No fine-tuning, training-set selection, or restriction to the 20 possible test labels is applied.

The same RGB crop goes to both checkpoints. Resize the shorter edge to 256 with bicubic interpolation and center-crop once to 224 × 224. Each save converts the preceding decoded RGB image to JPEG and back. The block alignment stays fixed. All branches restart from the same crop. Normalization after compression uses RGB means [0.485, 0.456, 0.406] and standard deviations [0.229, 0.224, 0.225] on the 0–1 scale. The common crop controls input differences and does not reproduce the separate model-card evaluation recipes.

| Branch | JPEG settings | Measured save numbers |
| --- | --- | --- |
| base | No further encoding | 0 |
| q95, q75, q50, q25, q10 | Fixed quality, 4:2:0 chroma subsampling | 1, 2, 5, 10, 20 |
| full | Q50 with full 4:4:4 chroma resolution | 1, 2, 5, 10, 20 |
| mixed | Q90 on odd saves and Q50 on even saves, 4:2:0 | 2, 10, 20 |

This gives 34 conditions per image and 68,000 model predictions. Each model processes exactly the same pixels. For the controls compare matching save counts ending at Q50. The sampling control changes color resolution, which can also change file size. The alternating control changes the quality history, so it cannot isolate the effect of any single intermediate save.

The main comparison subtracts accuracy at save 1 from accuracy at save 20, averaging the five fixed qualities equally within image. The first-save and total changes are separate. The model contrast is the DeiT change minus the ResNet change. Positive means a more favorable change for DeiT. A higher final accuracy and a smaller drop are different claims. Bootstrap intervals use 5,000 draws with seed 130, resampling images with replacement within each class. The same images are paired across conditions and models. Intervals are percentile intervals conditional on these classes. Individual quality and control comparisons are exploratory and have no multiple-comparison correction.

## Files and checks

| Path | Purpose |
| --- | --- |
| results/manifest.csv | Input identifiers, archive paths, class indices and SHA-256 hashes |
| results/class_index.csv | The 1,000 output IDs mapped to synsets and readable names |
| results/observations.csv | One row per image and condition. Top five class IDs are space separated. Confidence and true-label probability range from 0 to 1. The RGB hash identifies the decoded pixels. |
| results/summary.csv | Overall, dataset and class summaries. Select group All for the main estimates. Blank cells indicate undefined comparisons. |
| results/contrasts.csv | Paired changes and 95% intervals. Average rows exclude the control branches. |
| results/cpu_replay.csv and replay_check.csv | CPU replay on the first sorted image of every class, all 34 conditions, and agreement checks |
| results/environment.json | Backend, versions, run settings and hashes |
| results/figures | Charts in PNG and PDF. Whiskers in figure 2 show paired 95% intervals. |
| src/prepare.py and study.py | Sources, hashes, preprocessing, classification and JPEG implementation |
| src/experiment.py and analysis.py | Inference, resumable checkpoints, summaries and paired resampling |
| src/check.py | Tests for iterative saving, a 20-round lossless PNG control, valid labels, complete pairing, independent accuracy calculations and CPU consistency |
| src/demo.py and explorer.html | Offline viewer builder and optional local photo inference |
| src/plots.py and run_all.py | Chart creation and full reproduction workflow |

## Scope and sources

The two checkpoints differ in training recipe, capacity and architecture. The results describe these models on the sampled classes. The data are balanced across 20 selected classes, half dog breeds, and do not represent all ImageNet categories. Resizing, editing, screenshots or grid shifts between saves may behave differently. Compression quality is a codec setting, not a percentage of information retained.

- [fast.ai Imagenette and Imagewoof](https://github.com/fastai/imagenette) and [ImageNet class index](https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json)
- [ResNet-18 A1 checkpoint](https://huggingface.co/timm/resnet18.a1_in1k) and [original residual network paper](https://arxiv.org/abs/1512.03385)
- [DeiT-Tiny checkpoint](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k) and [DeiT paper](https://arxiv.org/abs/2012.12877)

The repository contains selected example crops for the comparison. The original photographs belong to their respective owners. The full archives and pretrained weights are fetched separately from the sources above.
