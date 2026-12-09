#!/usr/bin/env bash
# One-time setup for the benchmark: the official renderer and the three official scorers.
#
# The bricknet conda env stays untouched. Everything extra goes into a virtualenv layered on top of it
# (it sees the env's torch, transformers and bricknet), so a scorer dependency can never replace torch.
#
#   bpy + bricknet-render      BrickNet's renderer (Blender Cycles)
#   X11 libraries              bpy links against them and the container has none; taken from conda-forge
#   glb/                       the renderer's part meshes, 1.9 GB, into $BRICKNET_DATA/glb
#   torchvision                the build that matches the installed torch
#   open_clip_torch            PE-Core                (eval/pe.py)
#   qwen-vl-utils              Qwen2-VL preprocessing (eval/vqascore.py)
#   three scoring models       about 35 GB in the Hugging Face cache
#
# Usage (repo root):  bash nzd-supertry/step6_render_score/benchmark/setup_env.sh
# Overridable: VENV, TORCH_INDEX (wheel index matching the installed torch), HF_ENDPOINT (a Hugging Face mirror),
#              MAMBA (path of mamba or conda, used only if bpy cannot find its X11 libraries),
#              BPY_SPEC (the Blender build). The default is 5.1.2: with NVIDIA driver 550 (CUDA 12.4), bpy 5.3
#              lists the GPU but renders on the CPU without saying so; 5.1.2 renders on the GPU.
set -euo pipefail
source "$(dirname "$0")/../../../brickicl/env.sh"

VENV=${VENV:-$HOME/.venvs/render_score}
TORCH_INDEX=${TORCH_INDEX:-https://download-r2.pytorch.org/whl/cu126}
MAMBA=${MAMBA:-$HOME/miniforge3/bin/mamba}
BPY_SPEC=${BPY_SPEC:-bpy==5.1.2}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

echo "== virtualenv $VENV"
[ -d "$VENV" ] || python -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
python -c 'import numpy, torch, transformers
print(f"torch=={torch.__version__}\nnumpy=={numpy.__version__}\ntransformers=={transformers.__version__}")' > "$VENV/constraints.txt"
cat "$VENV/constraints.txt"

echo "== packages"
# torchvision first and only from the torch index: the newest build on PyPI targets a newer torch and CUDA.
pip install -q -c "$VENV/constraints.txt" --index-url "$TORCH_INDEX" torchvision
pip install -q -c "$VENV/constraints.txt" "$BPY_SPEC" open_clip_torch qwen-vl-utils pillow
pip install -q --no-deps -e baseline/bricknet/BrickNet-Render

echo "== X11 libraries for bpy"
# Only the missing libraries are exposed, as symlinks in $VENV/xlibs, not the whole conda-forge lib directory.
# run_benchmark.sh puts $VENV/xlibs on LD_LIBRARY_PATH for the renderer alone.
if ! python -c "import bpy" 2>/dev/null; then
    [ -d "${VENV}_xlibs" ] || "$MAMBA" create -y -q -p "${VENV}_xlibs" -c conda-forge \
        xorg-libxrender xorg-libxi xorg-libxfixes xorg-libxt xorg-libsm xorg-libice libxkbcommon libgl
    mkdir -p "$VENV/xlibs"
    for lib in libGL.so.1 libGLX.so.0 libGLdispatch.so.0 libICE.so.6 libSM.so.6 libX11.so.6 libXau.so.6 libXdmcp.so.6 \
               libXext.so.6 libXfixes.so.3 libXi.so.6 libXrender.so.1 libXt.so.6 libxcb.so.1 libxkbcommon.so.0; do
        ln -sf "${VENV}_xlibs/lib/$lib" "$VENV/xlibs/$lib"
    done
fi
LD_LIBRARY_PATH="$VENV/xlibs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python -c 'import bpy, open_clip, qwen_vl_utils, torch, torchvision
print("bpy", bpy.app.version_string, "| open_clip", open_clip.__version__, "| torch", torch.__version__, "| torchvision", torchvision.__version__)'

echo "== part meshes for the renderer"
[ -n "$(ls -A "$BRICKNET_DATA/glb" 2>/dev/null)" ] || python -m bricknet_render fetch-glbs
echo "glb files: $(find "$BRICKNET_DATA/glb" -name '*.glb' | wc -l)"

echo "== scoring models"
HF_HUB_OFFLINE=0 python -c 'import open_clip
from huggingface_hub import snapshot_download
for repo in ("google/siglip2-giant-opt-patch16-384", "Qwen/Qwen2-VL-7B-Instruct"):
    print(repo, "->", snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]), flush=True)
open_clip.create_model_and_transforms("PE-Core-bigG-14-448", pretrained="meta")  # downloads through open_clip
open_clip.get_tokenizer("PE-Core-bigG-14-448")
print("PE-Core-bigG-14-448 ok")'
echo "SETUP DONE"
