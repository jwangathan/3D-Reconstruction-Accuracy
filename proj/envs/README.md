# Environments

| Env | Used for | Python |
|---|---|---|
| `cs444_final_proj` | our own code: `models/classical`, `models/neural`, `scripts/`, `common/` | 3.15 |
| `colmap_baseline` | `baselines/classic` (pycolmap 4.x) | 3.11 |
| `vggt_baseline` | `baselines/feed_forward`, `models/feed-forward/vggt.ipynb` (pycolmap 3.10) | 3.11 |
| `nerfstudio` | `baselines/neural` (nerfacto, splatfacto/3DGS) | 3.11 |

`colmap_baseline` and `vggt_baseline` need different pycolmap versions, so they are separate envs.

All commands below are run from `proj/`.

## 1. Create an env

```bash
conda env create -f envs/<name>.yml
conda activate <name>
```

To update an existing env after editing its yml: `conda env update -f envs/<name>.yml --prune`.

## 2. Install PyTorch (every env)

None of the yml files install torch themselves, because the right wheel depends on the platform:

- **macOS (Apple Silicon, MPS):**
  ```bash
  pip install torch torchvision
  ```
- **Windows / Linux with an NVIDIA GPU:** use the CUDA wheel index. Get the exact command for your
  driver's CUDA version from the selector at https://pytorch.org/get-started/locally/. It looks like:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ```
  A plain `pip install torch` on Windows installs a **CPU-only** build.

Check the install:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"
```

`cs444_final_proj` and `colmap_baseline` don't import torch in the pipeline itself, so you can skip
this step there unless you're running `models/neural/nerf.ipynb` (`cs444_final_proj`).

## 3. Env-specific extras

### `vggt_baseline`

The VGGT repo is not in git. Clone it, then install it into the env without its dependencies
(its `pyproject.toml` pins `numpy<2` and an old torch, which the yml file supersedes):

```bash
git clone https://github.com/facebookresearch/vggt.git models/feed-forward/vggt
pip install -e models/feed-forward/vggt --no-deps
python -c "import vggt; print(vggt.__file__)"
```

The VGGT-1B weights download from Hugging Face on first run (about 5 GB).

### `nerfstudio`

`nerfstudio` lists torch as a dependency, so `conda env create` already installs a torch wheel.
On macOS that wheel works. On **Windows/Linux + NVIDIA** it is CPU-only, so replace it with the CUDA build
(`--no-deps` keeps pip from upgrading numpy past `<2`):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --force-reinstall --no-deps
```

**Windows GPU prerequisites** (needed to compile CUDA extensions):
1. NVIDIA driver plus the **CUDA Toolkit**, matching the CUDA version of the torch wheel (e.g. 12.8 for `cu128`).
2. **Visual Studio 2022 Build Tools** with the "Desktop development with C++" workload.
3. Run the build commands below from the **"x64 Native Tools Command Prompt for VS 2022"**, with the env activated.

Optional but much faster for nerfacto: build **tiny-cuda-nn**. Without it, nerfacto falls back to
a slower pure-torch implementation.
```bash
pip install ninja
pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
```

**3DGS (splatfacto)** uses `gsplat`, which compiles its CUDA kernels the first time you run it, so the
same toolchain is required. Prebuilt wheels may also exist: see https://docs.gsplat.studio/whl.

Follow nerfstudio's own Windows install notes (https://docs.nerf.studio/quickstart/installation.html)
for torch/CUDA version combinations that are known to work.

Check the install:
```bash
ns-train --help
python -c "import gsplat, torch; print(gsplat.__version__, torch.cuda.is_available())"
```

## 4. Jupyter kernels

Every env includes `ipykernel`. Register each env so notebooks can select it:
```bash
python -m ipykernel install --user --name <name> --display-name <name>
```

## Notes

- The yml files list only top-level packages, mostly unpinned. Pinned versions mean the code
  depends on them (pycolmap 3.10 for VGGT's COLMAP export, `numpy<2` for nerfstudio) or they match
  VGGT's `requirements.txt`. To record the exact versions that worked on a machine, run
  `pip freeze > envs/<name>.lock.txt`. That file is for reference only, not for cross-platform installs.
- Data (`data/`) and training outputs (`outputs/`) are not in git.
