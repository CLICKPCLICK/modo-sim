# Security policy

## Supported versions

Security fixes go into the `main` branch and the next release on [PyPI](https://pypi.org/project/modo-sim/).
Older releases are not patched, so please upgrade to the latest version.

## Reporting a vulnerability

Please **do not open a public issue** for a security problem. Report it privately through GitHub's
[private vulnerability reporting](https://github.com/CLICKPCLICK/modo-sim/security/advisories/new) for this
repository. If you cannot use GitHub, e-mail the maintainer at
[raopriyanshu.2007@gmail.com](mailto:raopriyanshu.2007@gmail.com) with "Modo security" in the subject.

Please include:

- what is affected (file, function, command or workflow);
- how to reproduce it, with the smallest example you have;
- the `modo-sim` version or commit, your Python version and operating system;
- what an attacker could do with it.

## What to expect

- A first reply within **7 days**.
- An assessment, and a plan if the report is confirmed, within **30 days**.
- A fix in a new release, announced in a GitHub security advisory and in the
  [changelog](https://clickpclick.github.io/modo-website/changelog/). You are credited in the advisory unless
  you ask otherwise.

Please give us a reasonable time to release a fix before you disclose the problem publicly.

## Scope

In scope:

- the `modo_sim` package, the scripts in `benchmarks/`, `examples/` and `scripts/`;
- the GitHub Actions workflows in `.github/workflows/`;
- the official Hugging Face models, datasets and Spaces listed below.

Out of scope (please report these to their own projects): MuJoCo, PyTorch, Gymnasium, Hugging Face libraries,
and the website's hosting (GitHub Pages) and forms (Pageclip).

## Official sources

Modo is published only from these accounts. Treat anything else that claims to be Modo (another PyPI
package, a re-uploaded checkpoint, a look-alike repository) as unofficial, and report it as above.

| Where | Official name |
| --- | --- |
| GitHub | [`CLICKPCLICK/modo-sim`](https://github.com/CLICKPCLICK/modo-sim) (code), [`CLICKPCLICK/modo-website`](https://github.com/CLICKPCLICK/modo-website) (website) |
| PyPI | [`modo-sim`](https://pypi.org/project/modo-sim/) |
| Website | [clickpclick.github.io/modo-website](https://clickpclick.github.io/modo-website/) |
| Hugging Face models | [`clickpclick/modo-fidelity-kit`](https://huggingface.co/clickpclick/modo-fidelity-kit), [`clickpclick/modo-pusht-diffusion`](https://huggingface.co/clickpclick/modo-pusht-diffusion), [`clickpclick/modo-posts-world-models`](https://huggingface.co/clickpclick/modo-posts-world-models) |
| Hugging Face datasets | [`clickpclick/modo-pusht`](https://huggingface.co/datasets/clickpclick/modo-pusht), [`clickpclick/modo-pusht-expert-lerobot`](https://huggingface.co/datasets/clickpclick/modo-pusht-expert-lerobot), [`clickpclick/modo-pusht-expert-lerobot-pixels`](https://huggingface.co/datasets/clickpclick/modo-pusht-expert-lerobot-pixels), [`clickpclick/modo-pushl`](https://huggingface.co/datasets/clickpclick/modo-pushl), [`clickpclick/modo-pusht-posts`](https://huggingface.co/datasets/clickpclick/modo-pusht-posts) |
| Hugging Face Spaces | [`clickpclick/modo-world-model-vs-physics`](https://huggingface.co/spaces/clickpclick/modo-world-model-vs-physics), [`clickpclick/modo-pusht-env`](https://huggingface.co/spaces/clickpclick/modo-pusht-env) |
| DOI | [10.5281/zenodo.24980992](https://doi.org/10.5281/zenodo.24980992) |

Problems in the Hugging Face models, datasets or Spaces (for example a file that should not be there) are in
scope too; report them the same way.

## Using Modo safely

- **Load checkpoints only from the official sources above or from people you trust.** World models and
  policies are PyTorch checkpoints. Since version 0.9 Modo loads them with `torch.load(..., weights_only=True)`
  (`modo_sim.checkpoints.safe_load`), which refuses files that hold Python objects beyond tensors and plain
  containers; older Modo versions used `weights_only=False`, where a checkpoint file could run code when loaded.
  Since the version after 0.9.0 this holds for every loader in the package, including the residual and ensemble
  baselines: a file in an older format is refused unless you pass `trust=True` or set `MODO_TRUST_CHECKPOINTS=1`
  (with a warning), and `python -m modo_sim.checkpoints convert OLD.pt NEW.pt` re-saves a file you trust in
  the safe format. The only full unpickling left is a training run reading back its own resume file
  (`modo_sim.checkpoints.trusted_resume_load`); never point a resume path at a downloaded file.
  `tests/test_safe_loading.py` fails if any other `torch.load` without `weights_only=True` is added.
- **World models given as `package.module:Class`** in the benchmark are imported and run as Python code; only
  score models whose code you have read or trust.
- **Pin versions** when results must stay the same: `pip install modo-sim==<version>`, and a `revision=` (a
  commit hash) for Hugging Face downloads.
- **The package ships no network server.** The experimental RPC stub (no authentication, no input
  validation) moved from `modo_sim.env.rpc_server` to `examples/rpc_server.py` and is not installed. The old
  import path still works from a source checkout for one release, with a `DeprecationWarning`. If you run the
  example, keep it on `127.0.0.1`.
- **Never put tokens or keys in a notebook or a pull request.** Use environment variables or the platform's
  secrets (Kaggle and Colab both have one). If you leak one by mistake, revoke it first, then tell us.
