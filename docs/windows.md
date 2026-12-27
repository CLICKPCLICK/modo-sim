# Windows

Modo is tested in CI on Linux (Python 3.10 to 3.12) and has been run on Kaggle and Colab. Its dependencies
(MuJoCo, Gymnasium, NumPy, Pillow, and PyTorch for the training examples) all publish Windows wheels, so it
should install with `pip` alone. This page collects the commands and the usual problems. If something here
does not work on your machine, please say so in [Discussions](https://github.com/CLICKPCLICK/modo-sim/discussions)
or an [issue](https://github.com/CLICKPCLICK/modo-sim/issues/19), with the error text.

## 1. Install Python and a virtual environment

Install Python 3.10, 3.11 or 3.12 from [python.org](https://www.python.org/downloads/windows/) and tick
"Add python.exe to PATH". Then, in **PowerShell**:

```powershell
py -3.12 -m venv modo-env
modo-env\Scripts\activate
python -m pip install --upgrade pip
pip install modo-sim
```

If PowerShell refuses to run `activate` ("running scripts is disabled on this system"), allow local scripts
for your user once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

In the classic Command Prompt (`cmd`) use `modo-env\Scripts\activate.bat` instead.

## 2. Check that it works

```powershell
python -c "import gymnasium as gym, modo_sim; e = gym.make('ModoPushT-v0', obs_mode='state'); print(e.reset(seed=0)[1])"
```

This prints the start coverage and success flag. For images, the demo renders a GIF of the scripted expert:

```powershell
git clone https://github.com/CLICKPCLICK/modo-sim
cd modo-sim
python examples/demo_rollout.py --eval 5
```

## 3. Training examples (PyTorch)

```powershell
pip install "modo-sim[train]"
```

This pulls the default PyTorch wheel. To keep the download small on a machine without an NVIDIA GPU, install
the CPU build first, then Modo:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "modo-sim[train]"
```

## Common problems

| Problem | Fix |
| --- | --- |
| Not sure what is wrong | Run `modo-eval doctor`: it checks MuJoCo, rendering, the extras and the cache folders and prints a fix for each problem. |
| `No module named modo_sim` | The virtual environment is not active: run `modo-env\Scripts\activate` again in this terminal. |
| A rendering error mentioning `MUJOCO_GL`, `egl` or `osmesa` | Those backends are for Linux. On Windows leave `MUJOCO_GL` unset (or set it to `glfw`): `Remove-Item Env:MUJOCO_GL` or `$env:MUJOCO_GL = "glfw"`. Notebooks copied from Kaggle or Colab set `MUJOCO_GL=egl`; delete that line. |
| No display (remote server, CI) | Use `obs_mode="state"`, which needs no OpenGL. |
| Scripts with `--workers N` or `vectorization_mode="async"` hang or restart | Windows starts worker processes fresh, so the code that creates them must sit under `if __name__ == "__main__":`. The scripts in `benchmarks/`, `training/` and `examples/` already do this; your own scripts need it too. |
| Commands from the README use `\` line breaks or `export` | Those are Linux shell syntax. In PowerShell write the command on one line (or end lines with a backtick `` ` ``) and set variables with `$env:NAME = "value"`. |
| `hf download ...` is not found | It comes with `huggingface_hub` (installed by `modo-sim[train]`); activate the environment again or open a new terminal after installing, and check with `pip show huggingface_hub`. |
| Long path errors while cloning or installing | Enable long paths once: run PowerShell as administrator and `New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force`, or clone into a short folder such as `C:\src`. |

## Are Windows results comparable with Linux ones?

MuJoCo physics differs in the last digits between platforms, and after many contact steps that can flip a single episode. The `Platform agreement` workflow (`.github/workflows/platform-agreement.yml`) runs the scripted planners and, when they load, the kit's Diffusion Policies in physics (state observations, since those CI runners have no OpenGL) on Linux, macOS and Windows. It is started by hand (`workflow_dispatch`) for now. Then `scripts/compare_platform_summaries.py` checks that no pair of policies more than 0.02 apart in final coverage changes order. For full result files it also checks that Spearman and MMRV stay within 0.05. Leaderboard numbers are still defined on Linux with the pinned MuJoCo (`modo-sim[bench]`).

See [Get started](getting-started.md) for the rest of the API.
