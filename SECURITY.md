# Security policy

## Supported versions

Security fixes are made for the latest release of `modo-sim` on PyPI and for the `main` branch.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately through
GitHub's [private vulnerability reporting](https://github.com/CLICKPCLICK/modo-sim/security/advisories/new)
for this repository. Include what is affected, how to reproduce it, and the version or commit.

You should get a first reply within a week. If the report is confirmed, a fix is released and the
report is credited in the advisory unless you ask otherwise.

## Scope

Modo is a research simulator. Its code loads model checkpoints with PyTorch and downloads files from
Hugging Face; load checkpoints only from sources you trust.
