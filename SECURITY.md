# Security policy

## Supported versions

| Version | Security fixes |
| --- | --- |
| Latest release of `modo-sim` on [PyPI](https://pypi.org/project/modo-sim/) | Yes |
| `main` branch | Yes |
| Older releases | No; please upgrade |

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
- the GitHub Actions workflows in `.github/workflows/`.

Out of scope (please report these to their own projects): MuJoCo, PyTorch, Gymnasium, Hugging Face libraries,
and the website's hosting (GitHub Pages) and forms (Pageclip).

## Using Modo safely

- **Load checkpoints only from sources you trust.** World models and policies are PyTorch checkpoints, and
  Modo loads them with `torch.load(..., weights_only=False)`; a checkpoint file can run code when it is loaded.
  The official ones are in the [`clickpclick`](https://huggingface.co/clickpclick) Hugging Face account.
- **World models given as `package.module:Class`** in the benchmark are imported and run as Python code; only
  score models whose code you have read or trust.
- Downloads from Hugging Face go through `huggingface_hub`; pin a revision if you need the files to stay
  the same.
