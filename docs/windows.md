# Windows

Modo's test suite runs in CI on Windows and macOS as well as Linux: Python 3.12 on every pull request, and
Python 3.10 and 3.12 every week (the `Windows and macOS (scheduled)` workflow). Its dependencies (MuJoCo, Gymnasium,
NumPy, Pillow, and PyTorch for the training examples) all publish Windows wheels, so it installs with `pip` alone. This page collects the commands and the usual problems. If something here
does not work on your machine, please say so in [Discussions](https://github.com/CLICKPCLICK/modo-sim/discussions)
or an [issue](https://github.com/CLICKPCLICK/modo-sim/issues/19), with the error text.

## 1. Install Python and a virtual environment

Install Python 3.10 to 3.14 from [python.org](https://www.python.org/downloads/windows/) and tick
"Add python.exe to PATH". Open **PowerShell normally** (not "Run as administrator": an administrator window
starts in `C:\Windows\System32`, where you cannot create folders, so the virtual environment and `git clone`
fail with "Permission denied"). Then:

```powershell
cd $HOME
py -0                      # lists the installed Python versions; use one of them below
py -3.12 -m venv modo-env  # or -3.14, -3.11, ... whichever py -0 shows
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # once per user; answer Y
.\modo-env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install modo-sim
modo-eval doctor
```

`py -3.12` fails with "No suitable Python runtime found" if 3.12 is not installed; pick a version from `py -0`.
`Set-ExecutionPolicy` lets PowerShell run the environment's activation script ("running scripts is disabled on
this system" otherwise). The prompt starts with `(modo-env)` once the environment is active. In the classic
Command Prompt (`cmd`) use `modo-env\Scripts\activate.bat` instead.

Install inside the environment. A `pip install` outside it goes into your main Python, where the `modo-eval`
command is often not found because Python's `Scripts` folder is not on `PATH`.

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

To run the test suite from a clone, use all CPU cores; one process takes hours on a laptop:

```powershell
pip install -e ".[dev,train]"
pytest -q -n auto
```

These steps were followed on a desktop Windows machine (Windows PowerShell 5.1, Python 3.14.10, 1 January 2027):
the install, `modo-eval doctor` (12 checks ok, rendering with the default `glfw` backend) and the test suite
ran. That run found two problems, both fixed: the doctor printed the wrong backend name when `MUJOCO_GL` is unset,
and two GitHub-action tests called the WSL `bash.exe` launcher, which is not a POSIX shell; they are now skipped
on Windows.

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
| `Permission denied` or `could not create work tree dir` | PowerShell was started as administrator and is in `C:\Windows\System32`. Open it normally, or run `cd $HOME` first. |
| Not sure what is wrong | Run `modo-eval doctor`: it checks MuJoCo, rendering, the extras and the cache folders and prints a fix for each problem. |
| `No module named modo_sim`, or `modo-eval` is not recognised | The virtual environment is not active: run `.\modo-env\Scripts\Activate.ps1` again in this terminal (the prompt then starts with `(modo-env)`). |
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
