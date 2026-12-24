<p align="center">
    <a href="">
<img width="765" alt="JAVEdit" src="assets/title.png">
     </a>
</p>
<p align="center">
    <a href="https://scholar.google.com.hk/citations?user=-WKfgd0AAAAJ&hl=zh-CN"><strong>Yinan Chen <sup>1★</sup></strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=6pS2epEAAAAJ&hl=en"><strong>Chuming Lin <sup>2★</sup></strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=edoqkgoAAAAJ&hl=en"><strong>Zhennan Chen <sup>3</sup></strong></a>
    ·
    <a href=""><strong>Yuxiang Zeng <sup>4</sup></strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=-OxQlHsAAAAJ&hl=zh-CN"><strong>Junwei Zhu <sup>2</sup></strong></a>
    ·
    <br>
    <a href=""><strong>Xijie Huang <sup>5</sup></strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=pjcYzvYAAAAJ&hl=en"><strong>Chengming Xu <sup>2</sup></strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=8V6O60gAAAAJ&hl=zh-CN"><strong>Yali Bi <sup>1</sup></strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=2yj541QAAAAJ&hl=en"><strong>Donghao Luo <sup>2</sup></strong></a>
    ·
    <a href="https://scholar.google.com/citations?hl=zh-CN&user=m3KDreEAAAAJ"><strong>Zhucun Xue <sup>1</sup></strong></a>
    ·
    <br>
    <a href="https://huuxiaobin.github.io/"><strong>Xiaobin Hu <sup>6</sup></strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=fqte5H4AAAAJ"><strong>Chengjie Wang <sup>2</sup></strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=qYcgBbEAAAAJ"><strong>Yong Liu <sup>1</sup></strong></a>
    ·
    <a href="https://zhangzjn.github.io/"><strong>Jiangning Zhang <sup>1,2</sup></strong></a><a href="mailto:186368@zju.edu.cn"><sup>📧</sup></a>
    ·
    <a href="https://yanshuicheng.info/"><strong>Shuicheng Yan <sup>6</sup></strong></a>
</p>
<p align="center">
    <strong><sup>1</sup>Zhejiang University</strong> &nbsp;&nbsp;&nbsp;
    <strong><sup>2</sup>YouTu Lab, Tencent</strong> &nbsp;&nbsp;&nbsp;
    <strong><sup>3</sup>Nanjing University</strong>
    <br>
    <strong><sup>4</sup>University of Auckland</strong> &nbsp;&nbsp;&nbsp;
    <strong><sup>5</sup>Fudan University</strong> &nbsp;&nbsp;&nbsp;
    <strong><sup>6</sup>National University of Singapore</strong>
</p>
<p align="center">
    <a href='https://arxiv.org/abs/2606.03168'>
      <img src='https://img.shields.io/badge/arXiv-PDF-red?style=flat&logo=arXiv&logoColor=red' alt='arXiv PDF'>
    </a>
    <a href="https://huggingface.co/datasets/Coraxor/JAVEdit-100k">
      <img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Hugging%20Face&message=Dataset&color=yellow">
    </a>
    <a href="https://huggingface.co/datasets/Coraxor/JAVEdit-100k-split">
      <img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Hugging%20Face&message=Dataset%20(Split)&color=yellow">
    </a>
    <a href="">
      <img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Hugging%20Face&message=Model%20(Under%20Review)&color=lightgrey">
    </a>
    <a href='https://ryanchenyn.github.io/projects/JAVEdit'>
      <img src='https://img.shields.io/badge/JAVEdit-Website-green?style=flat&logo=googlechrome&logoColor=green' alt='webpage'>
    </a>
    <a href='https://github.com/RyanChenYN/JAVEdit'>
      <img src='https://img.shields.io/badge/JAVEdit-Code-black?style=flat&logo=github&logoColor=white' alt='code'>
    </a>
</p>

<a name="introduction"></a>

# :blush: Continuous Updates

This repository is the official implementation of **JAVEdit: Joint Audio-Visual Instruction-Guided Video Editing with Agentic Data Curation**. It collects the dataset, model, and benchmark resources for instruction-guided **joint audio-visual** video editing. If you find any work missing or have any suggestions, feel free to open a pull request or [contact us](#contact).

- **[2026-12-22]** We release [**JAVEdit-100k-split**](https://huggingface.co/datasets/Coraxor/JAVEdit-100k-split), the split version of our dataset. Every source and edited video comes as a silent video with separate voice, ambient sound and music tracks, which makes the data easier to refine and extend.


<a name="highlight"></a>

# ✨ Highlight!!!

<img src="assets/teaser.png" width="1000px">

While instruction-based video editing has made significant progress, **joint audio-visual editing** remains constrained by the absence of dedicated datasets and benchmarks. We bridge this gap with three tightly-coupled contributions:

1. **JAVEdit-100k — the first large-scale joint audio-visual editing dataset:** ~103K high-quality, human-centric editing triplets across <em>five categories</em> (Subject Editing, Background Editing, Subject Removal, Subject Addition, Speech Editing), all at 1280×720, 121 frames, 25 FPS, paired with free-form natural-language instructions.
2. **Agent-in-the-loop quality control:** a scalable, fully automated curation mechanism (Inspector + Orchestrator agents with a shared Problem Pattern Library) that detects failures, diagnoses root causes, and repairs the pipeline — raising the qualification rate from <em>36% to 82%</em> without manual bottlenecks.
3. **JAVEditBench — a human-aligned benchmark:** 250 curated source videos with manually reviewed instructions, evaluated by <em>six metrics across five dimensions</em> that jointly assess visual–audio quality, instruction compliance, and video fidelity (Spearman's ρ ≥ 0.81 with human preference).
4. **JAVEdit — a strong baseline:** obtained by fine-tuning LTX-2.3 with LoRA on JAVEdit-100k, outperforming all baselines on <em>five of six</em> JAVEditBench metrics, with a <em>29% relative gain</em> in audio-visual synchrony over the strongest sequential alternative.

# :mailbox_with_mail: Summary of Contents

- [Introduction](#introduction)
- [Highlight](#highlight)
- [Data Pipeline](#movie_camera-data-pipeline)
- [Benchmark Statistics](#sunflower-benchmark-statistics)
- [Installation](#hammer-installation)
  - [Install requirements](#1-install-requirements)
  - [Download pretrained checkpoints](#2-download-pretrained-checkpoints)
  - [Download JAVEdit-100k dataset](#3-download-the-javedit-100k-dataset)
- [Usage](#muscle-usage)
  - [Generate target videos](#1-generate-target-videos)
  - [Run JAVEditBench evaluation](#2-run-javeditbench-evaluation)
- [Experiments](#bar_chart-experiments)
- [Citation](#black_nib-citation)
- [Contact](#contact)

<a name="pipeline"></a>

# :movie_camera: Data Pipeline

<img src="assets/pipeline.png" width="1000px">

**Data construction pipeline of JAVEdit-100k.** Source videos from OpenHumanVid, VIDGEN-1M, and VGGSound undergo four stages: **(1) Preprocessing** — basic quality filtering (SyncNet A/V-sync + Koala-36M VTSS aesthetics), dense captioning (Qwen3-Omni), and audio source separation (SAM-Audio) into disentangled voice / music / ambient streams; **(2) Instruction Generation** — task selection, balanced least-frequently-used topic sampling from a curated vocabulary bank, and paired visual + audio instruction generation (Qwen3-235B); **(3) Editing Pipelines** — four dedicated pipelines covering five categories; **(4) Agent-in-the-loop Quality Control** — closed-loop detect → diagnose → repair → re-check.

### Agent-in-the-loop Quality Control

<img src="assets/agent.png" width="1000px">

An **Inspector** agent (Gemini) examines sampled outputs and produces structured quality reports, while an **Orchestrator** agent (Claude) classifies failures into three levels — **L1 Systemic**, **L2 Modular**, and **L3 Instance** — and applies targeted fixes. Verified solutions are stored in a **Problem Pattern Library** for cross-pipeline reuse, raising the overall qualification rate from **36% to 82%** over three rounds.

<a name="benchmark-statistics"></a>

# :sunflower: Benchmark Statistics

<img src="assets/statistics.png" width="1000px">

Statistical distributions of JAVEdit-100k and JAVEditBench. JAVEdit-100k is the only dataset that **jointly covers audio and visual editing with free-form natural-language instructions**:

| Dataset | Scale | Audio | Instruction | Agent Control | Resolution | Frame Count |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| InsViE-1M | ~1M | ✘ | ✔ | ✘ | 1024×576 | 25 |
| Señorita-2M | ~2M | ✘ | ✔ | ✘ | 1984×1280 | 100 |
| Ditto-1M | ~1M | ✘ | ✔ | ✘ | 1280×720 | 101 |
| OpenVE-3M | ~3M | ✘ | ✔ | ✘ | 1280×720 | 65–129 |
| AVI-Edit | ~73K | ✔ | ✘ | ✘ | 1280×720 | ~240 |
| **JAVEdit-100k (Ours)** | **~103K** | **✔** | **✔** | **✔** | **1280×720** | **121** |

<a name="installation"></a>

# :hammer: Installation

### 1. Install requirements

```bash
git clone git@github.com:RyanChenYN/JAVEdit.git
cd JAVEdit
conda create -n javeditbench python=3.12 -y
conda activate javeditbench
pip install -r metrics/requirements.txt
```

System dependencies:

- `ffmpeg` and `ffprobe` must be available on `PATH`.
- A CUDA driver compatible with **CUDA 12.8** is required for the tested PyTorch/vLLM stack.
- The MLLM-based metrics were tested with `vllm==0.11.1`; newer vLLM releases may require CUDA 13 and are not recommended for this setup.

### 2. Download pretrained checkpoints

All checkpoint locations are configured in `metrics/path.yml`. Download the following pretrained models and update the corresponding paths:

- [Qwen/Qwen3-Omni-30B-A3B-Thinking](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Thinking) — instruction compliance / video fidelity / AV-quality judge
- [Koala-36M/Training_Suitability_Assessment](https://huggingface.co/Koala-36M/Training_Suitability_Assessment) — VTSS visual quality
- [sarulab-speech/UTMOSv2](https://huggingface.co/sarulab-speech/UTMOSv2) — UTMOSv2 audio quality (`fold0_s42_best_model.pth`)
- [ByteDance/LatentSync](https://huggingface.co/ByteDance/LatentSync) — SyncNet lip-sync weight (`latentsync_syncnet.pt`). Face detection and 106-point landmarks use the insightface `buffalo_l` pack (`det_10g.onnx` + `2d106det.onnx`), downloaded automatically by `insightface` on first run into `<model_root>/models/buffalo_l/`.

After downloading, edit `metrics/path.yml` to point each entry to your local checkpoint directory. All paths are resolved relative to the location of `path.yml`.

### 3. Download the JAVEdit-100k dataset

The full training dataset and the JAVEditBench test set are hosted on Hugging Face:

```bash
huggingface-cli download --repo-type dataset --resume-download Coraxor/JAVEdit-100k --local-dir $YOUR_LOCAL_PATH
```

The benchmark metadata file [`benchmark_250.csv`](./benchmark_250.csv) (250 rows, 247 unique videos) is already shipped with this repository at the project root, so you do **not** need to download it from Hugging Face. If you only need the **JAVEditBench** source videos for evaluation (≈718 MiB), pull the tarball alone instead of the full dataset and extract it next to the CSV (i.e., into the repo root):

```bash
# From the repo root
huggingface-cli download --repo-type dataset \
    Coraxor/JAVEdit-100k benchmark_videos.tar.gz \
    --local-dir .

# Extract — produces ./benchmark_videos/ with 247 .mp4 files alongside benchmark_250.csv
tar -xzf benchmark_videos.tar.gz
```

The CSV references each source video as a relative path `benchmark_videos/<name>.mp4`, so once the archive is extracted in the repo root the evaluation pipeline resolves paths automatically.

<a name="usage"></a>

# :muscle: Usage

### 1. Generate target videos

Run your own joint audio-visual editing model on the **JAVEditBench** source videos to produce one edited (target) video per CSV row. Each edited video is matched to its source by the 32-character hash prefix in the filename, e.g.:

```text
0a16d2122d7b9e9fe6c2a6aa65b658e6.mp4                          # source
0a16d2122d7b9e9fe6c2a6aa65b658e6_0_edited_with_audio.mp4      # target
```

Three source videos are used by two tasks each (background editing and speech editing). Their targets must also name the task, as `<hash>__<task>.mp4` (e.g. `1188783e89231b967bc581a8a896c0ec__background_editing.mp4`), so that each output is scored against its own instruction; for all other sources the task part is optional. The evaluation stops with an error if a target cannot be matched to exactly one CSV row.

The benchmark CSV provides at least the following columns:

```text
video,task,prompt,detailed_prompt_cn
```

### 2. Run JAVEditBench evaluation

JAVEditBench provides a unified entry point for six metrics across five dimensions:

| Metric (`--metric`) | Dimension | Backbone |
| :--- | :--- | :--- |
| `vtss` | Visual Quality | Koala-36M VTSS |
| `utmos` | Audio Quality | UTMOSv2 |
| `syncnet` | Audio-Visual Synchrony | LatentSync SyncNet |
| `instruction_compliance` | Instruction Following | Qwen3-Omni |
| `video_fidelity` | Video Fidelity | Qwen3-Omni |
| `av_quality` | Holistic A/V Quality | Qwen3-Omni |

Run all metrics:

```bash
cd metrics

VLLM_WORKER_MULTIPROC_METHOD=spawn python evaluate.py \
    --video_dir /path/to/edited_videos \
    --bench_csv ../benchmark_250.csv \
    --output_path /path/to/eval_results \
    --metric syncnet vtss utmos av_quality instruction_compliance video_fidelity \
    --num_gpus 8 \
    --name javedit_eval
```

Run only the lightweight (non-MLLM) metrics on a single GPU:

```bash
python evaluate.py \
    --video_dir /path/to/edited_videos \
    --bench_csv ../benchmark_250.csv \
    --metric utmos \
    --num_gpus 1 \
    --name javedit_utmos
```

Each run writes a detailed `*_results.json` and a `*_summary.csv` to `--output_path`; runtime logs are written to `metrics/logs/`. Use `VLLM_WORKER_MULTIPROC_METHOD=spawn` whenever the Qwen3-Omni metrics are involved.

<a name="experiments"></a>

# :bar_chart: Experiments

### Quantitative Comparison

**Quantitative comparison on JAVEditBench across five evaluation dimensions.** JAVEdit ranks first on **five of six** metrics. Best results are **bolded**.

| Method | Visual Quality ↑ | Audio Quality ↑ | A/V Sync ↑ | Instruction Compliance ↑ | Video Fidelity ↑ | A/V Quality ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| AVED | 0.0568 | 1.79 | 0.0798 | 3.00 | 3.92 | 3.08 |
| AVI-Edit | **0.0600** | 2.32 | 0.2614 | 3.58 | 3.84 | 3.94 |
| Sequential | 0.0549 | 2.38 | 0.2815 | 4.03 | 4.12 | 3.53 |
| InstructAV2AV | 0.0570 | 1.77 | 0.1990 | 3.65 | 4.12 | 3.62 |
| DAJA | 0.0499 | 2.31 | 0.1959 | 4.17 | 4.30 | 3.81 |
| **JAVEdit (Ours)** | 0.0596 | **2.43** | **0.3636** | **4.23** | **4.33** | **4.01** |

Compared with the strongest **Sequential** cascade (Kiwi-Edit + HunyuanVideo-Foley), joint modeling yields a **29% relative gain** in audio-visual synchrony, validating the necessity of joint audio-visual modeling and agent-curated data.

### Qualitative Comparison

<img src="assets/qualitative.png" width="1000px">

**Qualitative comparison on JAVEditBench.** Rows correspond to the five editing categories; columns show the source video and the outputs of each method. JAVEdit consistently generates edits that are visually coherent, semantically faithful to the instruction, and temporally synchronized across both modalities.

<a name="citation"></a>

# :black_nib: Citation

If you find **JAVEdit** useful for your research, please consider giving a star ⭐ and citation 📝 :)

```bibtex
@article{chen2026javedit,
  title={JAVEdit: Joint Audio-Visual Instruction-Guided Video Editing with Agentic Data Curation},
  author={Chen, Yinan and Lin, Chuming and Chen, Zhennan and Zeng, Yuxiang and Zhu, Junwei and Huang, Xijie and Xu, Chengming and Bi, Yali and Luo, Donghao and Xue, Zhucun and Hu, Xiaobin and Wang, Chengjie and Liu, Yong and Zhang, Jiangning and Yan, Shuicheng},
  journal={arXiv preprint arXiv:2606.03168},
  year={2026}
}
```

<a name="contact"></a>

# ✉️ Contact

```
yinan.chen@zju.edu.cn
```

# :pray: Acknowledgements

JAVEdit is built upon and vendors components from many excellent open-source projects, including LTX-Video, Qwen3-Omni, Qwen3, Koala-36M, UTMOSv2, LatentSync, SAM-Audio, HunyuanImage-3.0, Wan2.2-Animate, OpenVE-3M, HunyuanVideo-Foley, MiniMax-Remover, and SAM3. We sincerely thank the authors for their contributions to the community.
