<div align="center">

# M-WAM: Motion-Centric World Action Model

**ICLR 2027**

Guangyang Wu<sup>1,2</sup>, Dingyi Zhao<sup>1</sup>, Xiaohong Liu<sup>1,4</sup>, Xiufeng Song<sup>1</sup>, Qi Li<sup>2</sup>, Qiuhong Shen<sup>2</sup>, Guangzhao Li<sup>1</sup>,
Yueming Lyu<sup>3</sup>, Guangtao Zhai<sup>1</sup>, Xinchao Wang<sup>2</sup>

<sup>1</sup>Shanghai Jiao Tong University &nbsp; <sup>2</sup>National University of Singapore &nbsp; <sup>3</sup>A*STAR &nbsp; <sup>4</sup>Shanghai Innovation Institute

[![arXiv](https://img.shields.io/badge/arXiv-2611.37674-b31b1b.svg)](https://arxiv.org/abs/2611.37674)
[![🤗 Model](https://img.shields.io/badge/%F0%9F%A4%97-Model-yellow.svg)](https://huggingface.co/WURO-AI/M-WAM)
[![🤗 Data](https://img.shields.io/badge/%F0%9F%A4%97-Data-orange.svg)](https://huggingface.co/collections/WURO-AI/m-wam)
[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://wuro-ai.github.io/M-WAM/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![WURO · World Understanding & Robotics](https://wuro-ai.github.io/badge/wuro.svg)](https://wuro-ai.github.io/)

</div>

<h3 align="center">Don't imagine pixels. Imagine 3D motion, and motion only.</h3>

<p align="center">
  <img src="assets/robotwin_lift_pot_forecast.webp" width="49%" alt="M-WAM's 3D motion forecast in simulation: lifting a pot with both arms">
  <img src="assets/real_robot_bag_packing_forecast.webp" width="49%" alt="M-WAM's 3D motion forecast on a real robot: bag packing">
</p>

## 📢 News

- **2026-12** M-WAM is accepted to **ICLR 2027** 🎉
- **2026-12** Training data with 3D geometry released on 🤗: [RoboTwin 2.0](https://huggingface.co/datasets/WURO-AI/M-WAM-RoboTwin) · [LIBERO](https://huggingface.co/datasets/WURO-AI/M-WAM-LIBERO).
- **2026-12** Inference and evaluation code released. Model weights coming soon on [🤗 Hugging Face](https://huggingface.co/WURO-AI/M-WAM).
- **2026-11** Paper released on [arXiv](https://arxiv.org/abs/2611.37674).

## ✨ Highlights

- 🎯 **Motion is the whole world model.** M-WAM predicts where every point will go. Never a pixel.
- 📈 **+10.9 points over predicting frames.** Same model, same data. Only the target changes.
- 🤖 **2× success on a real robot.** 46.7% vs. 23.3% for the best baseline.
- ⚡ **Up to 3× faster.** 81 ms per action chunk, 3.5 GB of GPU memory.

## 🔬 Under the hood

<p align="center">
  <img src="assets/architecture.webp" width="95%" alt="M-WAM architecture">
</p>

<table align="center">
<tr><th>📈 What to predict (RoboTwin)</th><th>⚡ Inference cost (RTX 4090)</th></tr>
<tr><td>

| Predicts | Success (%) |
|---|:---:|
| Future frame (RGB) | 82.2 |
| 2D motion | 86.2 |
| **3D motion (M-WAM)** | **93.1** |

</td><td>

| | Latency (ms) | Memory (GB) |
|---|:---:|:---:|
| Fast-WAM | 238 | 13.7 |
| ImageWAM | 134 | 10.1 |
| **M-WAM** | **81** | **3.5** |

</td></tr>
</table>

<p align="center">Full results in the <a href="https://arxiv.org/abs/2611.37674">paper</a> and on the <a href="https://wuro-ai.github.io/M-WAM/">project page</a>.</p>

## 📦 Data

Training data with per-frame geometry for computing dense 3D motion:

| Dataset | Demos | Size |
|---|:---:|:---:|
| [🤗 M-WAM-RoboTwin](https://huggingface.co/datasets/WURO-AI/M-WAM-RoboTwin) | 27,497 (50 tasks) | ~491 GB |
| [🤗 M-WAM-LIBERO](https://huggingface.co/datasets/WURO-AI/M-WAM-LIBERO) | 2,000 × 3 renderings | ~316 GB |

## 🛠️ Quick start

```bash
pip install -e .
python -m mwam.eval.run_libero_all --ckpt <checkpoint> --out results/libero -- \
    --normalization <checkpoint>/normalization.json --gemma data/weights/gemma-2-2b-it \
    --seg configs/seg_tracker.json
```

LIBERO-Plus: `mwam.eval.run_libero_plus_all`. RoboTwin 2.0: `mwam.eval.run_robotwin_all`.

## 📖 Citation

If you find M-WAM useful, please cite:

```bibtex
@misc{wu2026mwam,
  title         = {M-WAM: Motion-Centric World Action Model},
  author        = {Guangyang Wu and Dingyi Zhao and Xiaohong Liu and
                   Xiufeng Song and Qi Li and Qiuhong Shen and Guangzhao Li and
                   Yueming Lyu and Guangtao Zhai and Xinchao Wang},
  year          = {2026},
  eprint        = {2611.37674},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.37674},
}
```

## 📄 License

The code is released under the [Apache License 2.0](LICENSE).

Model weights and data are not covered by this license (see [NOTICE](NOTICE)):

- M-WAM is fine-tuned from NVIDIA's PixelDiT weights, which are released under the NVIDIA Source Code
  License-NC (NSCLv1). M-WAM weights are therefore for **non-commercial use** only.
- Gemma-2 is subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- Grounding DINO, SAM 2, LIBERO, LIBERO-Plus and RoboTwin are used under their own licenses and are
  not redistributed here.
