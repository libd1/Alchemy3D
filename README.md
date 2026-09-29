<h1 align="center">
  <img src="assets/logo.png" alt="Alchemy3D" width="88" height="88" valign="middle" />
  Alchemy3D
</h1>
<p align="center">
  <b>Scaling Versatile 3D Assets Editing with a Million-Scale Dataset</b>
</p>

<p align="center">
  Badi Li<sup>1,2,4</sup>,
  <a href="https://tianxinhuang.github.io/">Tianxin Huang</a><sup>1</sup>,
  Yu Zhou<sup>3</sup>,
  <a href="https://isee-ai.cn/~zhwshi/">Wei-Shi Zheng</a><sup>2,4</sup>,
  <a href="https://www.cs.hku.hk/index.php/people/academic-staff/mayi">Yi Ma</a><sup>1,2</sup>,
  <a href="https://scholar.google.com/citations?user=fe-1v0MAAAAJ&hl=zh-CN">Shenghua Gao</a><sup>1,2†</sup>
</p>
<p align="center">
  <sup>1</sup> The University of Hong Kong &nbsp;&nbsp;
  <sup>2</sup> Shenzhen Loop Area Institute<br>
  <sup>3</sup> Shanghai Innovation Institute &nbsp;&nbsp;
  <sup>4</sup> Sun Yat-Sen University
</p>
<p align="center">
  <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://libd1.github.io/Alchemy3D-Project/"><img src="https://img.shields.io/badge/Project-Page-0A7F5F.svg" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2609.34271"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
  <a href="https://huggingface.co/libadi/Alchemy3D"><img src="https://img.shields.io/badge/🤗-Model-yellow.svg" alt="Hugging Face Model"></a>
  <a href="https://modelscope.cn/models/libd55/Alchemy3D"><img src="https://img.shields.io/badge/-Model-624AFF.svg?logo=modelscope&logoColor=white&labelColor=555" alt="ModelScope Model"></a>
  <a href="https://huggingface.co/datasets/libadi/Alchemy3D-1M"><img src="https://img.shields.io/badge/🤗-Alchemy3D--1M-yellow.svg" alt="Dataset"></a>
  <a href="https://huggingface.co/datasets/libadi/GEdit3D-Bench"><img src="https://img.shields.io/badge/🤗-GEdit3D--Bench-yellow.svg" alt="Benchmark"></a>
  <a href="https://github.com/libd1/edit3dstudio"><img src="https://img.shields.io/badge/-evaluation-black.svg?logo=github&logoColor=white&labelColor=555" alt="Evaluation"></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" alt="Alchemy3D model-editing teaser: addition, removal, replacement, local appearance, global appearance, and animation." width="70%" />
</p>

**Alchemy3D** is a strong baseline model for **editing existing assets** while preserving identity and structure. 

We also release **Alchemy3D-1M** (1.25M unique assets, 1.38M edit pairs, 7 edit types) and **GEdit3D-Bench**. For evaluation, including several baselines, would be released at a separate repo: **[edit3dstudio](https://github.com/libd1/edit3dstudio)**.

## ✨ Features

### Versatile 3D editing
One model family covers six editing types on assets: Addition, Removal, Replacement, Local/Global Appearance, Animations.

Model Variants also support 3D Part Segmentation, given 1-8 number of 2D segmentation maps. 

## 🗺️ Roadmap

- [x] Pretrained Checkpoints & Inference Code
- [x] Datasets and Benchmarks
- [ ] Pipelines for automatically produce 2D segmentation maps for Alchemy3D-Segment
- [ ] Training code
- [ ] Evaluation codes would be released at ([edit3dstudio](https://github.com/libd1/edit3dstudio))

## 🛠️ Installation
The environmental setup is largely adopted from [TRELLIS.2](https://github.com/microsoft/TRELLIS.2). For users who already have environment ready for TRELLIS.2, you may directly test the models. Otherwise you may follow the instruction to prepare the environment.
### Prerequisites
- **System**: tested on **Linux**
- **Hardware**: NVIDIA GPU. 24GB is a practical minimum; H200 are the verified class

### Installation steps

```sh
git clone https://github.com/libd1/Alchemy3D.git
cd Alchemy3D
```

`--new-env` creates conda env `alchemy3d` with PyTorch 2.6.0 + CUDA 12.4. To reuse an existing env, drop `--new-env`. If several CUDA toolkits are installed, set `CUDA_HOME` first, e.g. `export CUDA_HOME=/usr/local/cuda-12.4`.

```sh
. ./setup.sh --new-env --basic --flash-attn --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm --blender
```

```
Usage: setup.sh [OPTIONS]
    --new-env       Create conda environment `alchemy3d`
    --basic         Core Python dependencies
    --flash-attn    flash-attention
    --cumesh        CuMesh 
    --o-voxel       O-Voxel
    --flexgemm      FlexGEMM 
    --nvdiffrast    nvdiffrast
    --nvdiffrec     nvdiffrec
    --blender       download blender 
```

GPUs without `flash-attn` (e.g. V100): install `xformers` and set `ATTN_BACKEND=xformers`. If Hugging Face is unreachable, use the ModelScope IDs below; loading falls back automatically.

The `setup.sh` download blender binary if `--blender` set, in this case, you are to set the blender path with `export BLENDER_PATH="$PWD/blender-4.3.2-linux-x64/blender"` everytime running. 

## 📦 Model Zoo
We release model weights on both Huggingface and ModelScope
| Model | Description | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- |
| **Alchemy3D** | Primary Model | [libadi/Alchemy3D](https://huggingface.co/libadi/Alchemy3D) | [libd55/Alchemy3D](https://modelscope.cn/models/libd55/Alchemy3D) |
| **Alchemy3D-Turbo** | Step-distilled Version | [libadi/Alchemy3D-Turbo](https://huggingface.co/libadi/Alchemy3D-Turbo) | [libd55/Alchemy3D-Turbo](https://modelscope.cn/models/libd55/Alchemy3D-Turbo) |
| **Alchemy3D-Flux** | Flux2 Encoder in place of DINOv3 for PBR Editing | [libadi/Alchemy3D-Flux](https://huggingface.co/libadi/Alchemy3D-Flux) | [libd55/Alchemy3D-Flux](https://modelscope.cn/models/libd55/Alchemy3D-Flux) |
| **Alchemy3D-Instruct** | Instruction-driven Variant | [libadi/Alchemy3D-Instruct](https://huggingface.co/libadi/Alchemy3D-Instruct) | [libd55/Alchemy3D-Instruct](https://modelscope.cn/models/libd55/Alchemy3D-Instruct) |
| **Alchemy3D-Segment** | Downstream Part Segmentation Model | [libadi/Alchemy3D-Segment](https://huggingface.co/libadi/Alchemy3D-Segment) | [libd55/Alchemy3D-Segment](https://modelscope.cn/models/libd55/Alchemy3D-Segment) |


## 🚀 Usage

Examples live under `assets/examples/edits/` and `assets/examples/segment/`.

### 1. Image-conditioned 3D editing

See [example.py](example.py). Alternatives: `libadi/Alchemy3D-Turbo`, `libadi/Alchemy3D-Flux` (or the ModelScope IDs above).

```python
from alchemy3d.pipelines import Pipeline
import o_voxel

pipe = Pipeline.from_pretrained(model_name_or_path="libadi/Alchemy3D")
pipe.cuda()

output = pipe.run(
    source="./assets/examples/edits/01/source.glb",
    image="./assets/examples/edits/01/target_image.png",
    comparison_video="example.mp4",
)[0]

glb = o_voxel.postprocess.to_glb(
    vertices=output.vertices,
    faces=output.faces,
    attr_volume=output.attrs,
    coords=output.coords,
    attr_layout=output.layout,
    voxel_size=output.voxel_size,
    aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target=1_000_000,
    texture_size=4096,
    remesh=True,
    remesh_band=1,
    remesh_project=0,
    verbose=False,
)
glb.export("example.glb")
```

### 2. Instruction-conditioned 3D editing

See [example-instruct.py](example-instruct.py).

```python
from alchemy3d.pipelines import Alchemy3DInstructPipeline

pipe = Alchemy3DInstructPipeline.from_pretrained("libadi/Alchemy3D-Instruct")
pipe.cuda()

instruction = open("./assets/examples/edits/01/instruction.txt").read()
output = pipe.run(
    source="./assets/examples/edits/01/source.glb",
    instruction=instruction,
    comparison_video="example-instruct.mp4",
)[0]
```

### 3. 3D part segmentation

See [example_segment.py](example_segment.py).

```python
from alchemy3d.pipelines import Alchemy3DSegmentPipeline

pipe = Alchemy3DSegmentPipeline.from_pretrained("libadi/Alchemy3D-Segment")
pipe.cuda()

images = [
    "./assets/examples/segment/01/instance/002.png",
    "./assets/examples/segment/01/instance/003.png",
]
meshes, preds = pipe.run(
    source="./assets/examples/segment/01/source.glb",
    image=[images],
    return_label=True,
    comparison_video="example-segment.mp4",
)
```

## 📂 Dataset, Benchmark, and Evaluation

| Resource | What it is | Links |
| :--- | :--- | :--- |
| **Alchemy3D-1M** | 1.25M assets, 1.38M pairs, 7 edit types | [HF](https://huggingface.co/datasets/libadi/Alchemy3D-1M) · [ModelScope](https://modelscope.cn/datasets/libd55/Alchemy3D-1M) |
| **GEdit3D-Bench** | Open-world edit benchmark | [HF](https://huggingface.co/datasets/libadi/GEdit3D-Bench) · [ModelScope](https://modelscope.cn/datasets/libd55/GEdit3D-Bench) |
| **edit3dstudio** | Evaluation code and baselines | [GitHub](https://github.com/libd1/edit3dstudio) |

## 🙏 Acknowledgements

Alchemy3D stands on **[TRELLIS.2](https://github.com/microsoft/TRELLIS.2)** (*Native and Compact Structured Latents for 3D Generation*, Xiang et al., Microsoft).

We also thanks the contribution of several baselines methods/models: [VoxHammer](https://huanngzh.github.io/VoxHammer-Page/), [Nano3D](https://github.com/JAMESYJL/Nano3D), [AnchorFlow](https://github.com/ZhenglinZhou/AnchorFlow), [3DEditFormer](https://github.com/LVLab-SMU/3DEditFormer), [PartFlow](https://github.com/Dennis-JwWeng/PartFlow) etc.

## ⚖️ License

Alchemy3D code is released under the [Apache License 2.0](LICENSE).

**O-Voxel** is installed from TRELLIS.2 and remains under the [MIT License](https://github.com/microsoft/TRELLIS.2/blob/main/LICENSE) © Microsoft Corporation. Other dependencies have their own terms:

- [nvdiffrast](https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt)
- [nvdiffrec](https://github.com/NVlabs/nvdiffrec/blob/main/LICENSE.txt)

## 📚 Citation

```bibtex
@misc{li2026scalingversatile3dassets,
      title={Scaling Versatile 3D Assets Editing with a Million-Scale Dataset}, 
      author={Badi Li and Tianxin Huang and Yu Zhou and Wei-Shi Zheng and Yi Ma and Shenghua Gao},
      year={2026},
      eprint={2609.34271},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2609.34271}, 
}
```
You may also consider citing TRELLIS.2 if you used Alchemy3D Model. 
