# Windows

Modo's test suite runs in CI on Windows and macOS as well as Linux: Python 3.12 on every pull request, and
Python 3.10 and 3.12 every week (the `Windows and macOS (scheduled)` workflow). Its dependencies (MuJoCo, Gymnasium,
NumPy, Pillow, and PyTorch for the training examples) all publish Windows wheels, so it installs with `pip` alone. This page collects the commands and the usual problems. If something here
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

## Tests and rendering on Windows and macOS

GitHub's Windows and macOS runners have no OpenGL driver, so tests that render images cannot open a renderer
there. `tests/conftest.py` tries to open a MuJoCo renderer once per run and prints the result at the top of the
test output, for example:

```text
modo-sim rendering: win32, MUJOCO_GL backend glfw: not available (FatalError: gladLoadGL error); rendering tests are reported as skipped
```

Where rendering is not available, a test that fails only because it cannot render is reported as skipped, with
the backend and the reason; every other failure is reported as usual. On a desktop Windows or macOS machine with a
graphics driver, the rendering tests run. `pytest -rs` lists the skipped tests; set `MODO_REQUIRE_RENDER=1` to
make a missing renderer a failure instead.

On the Windows CI runner (30 December 2026) 308 of about 2,030 tests were skipped this way; 1,654 passed. A few
more are skipped for other reasons listed with them: tests that spawn worker processes, optional packages that
are not installed, and the golden-physics tests, which compare against numbers recorded on Linux.

Since [issue #586](https://github.com/CLICKPCLICK/modo-sim/issues/586) the scheduled workflow gives the Windows
runner a software OpenGL driver: it downloads a pinned release of
[mesa-dist-win](https://github.com/pal1000/mesa-dist-win) (MIT licence), checks its SHA-256 hash, and puts Mesa's
`opengl32.dll` and `libgallium_wgl.dll` next to `python.exe` with `GALLIUM_DRIVER=llvmpipe`. Windows loads that
`opengl32.dll` before the system one, so MuJoCo's default `glfw` backend renders on the CPU, and the job sets
`MODO_REQUIRE_RENDER=1` so a missing renderer fails instead of skipping. You can do the same on a Windows machine
without a graphics driver. macOS has no such path: Apple's OpenGL framework is the only OpenGL that MuJoCo's `glfw`
backend can use there, MuJoCo's `osmesa` and `egl` backends are Linux only, and GitHub's macOS runners offer no
GPU context, so rendering tests stay skipped on macOS CI.

On macOS with Python 3.10 two
scripted-planner success tests fail ([issue #587](https://github.com/CLICKPCLICK/modo-sim/issues/587)); that entry of
the scheduled workflow is allowed to fail until they are fixed.

## Are Windows results comparable with Linux ones?

MuJoCo physics differs in the last digits between platforms, and after many contact steps that can flip a single episode. The `Platform agreement` workflow (`.github/workflows/platform-agreement.yml`) runs the scripted planners and, when they load, the kit's Diffusion Policies in physics (state observations, since those CI runners have no OpenGL) on Linux, macOS and Windows. It is started by hand (`workflow_dispatch`) for now. Then `scripts/compare_platform_summaries.py` checks that no pair of policies more than 0.02 apart in final coverage changes order. For full result files it also checks that Spearman and MMRV stay within 0.05. Leaderboard numbers are still defined on Linux with the pinned MuJoCo (`modo-sim[bench]`).

See [Get started](getting-started.md) for the rest of the API.
