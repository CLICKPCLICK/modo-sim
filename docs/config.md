# Config files for runs

Long `modo-eval` command lines are easy to get wrong and hard to share. Put the options in a YAML or JSON file
instead and pass it with `--config` (issue #448):

```yaml
# run.yaml
world-model: oracle
track: mixed
seeds: 30
workers: 4
bias: true
out: oracle_mixed.json
```

```bash
modo-eval --config run.yaml
modo-eval --config run.yaml --seeds 5   # a flag typed on the command line overrides the file
```

- Keys are the option names without the leading dashes: `world-model` and `world_model` both work. `modo-eval --help`
  lists them.
- Switches (`bias`, `strict`, `quiet`, ...) take `true` or `false`. A switch set to `true` in the file cannot be
  turned off from the command line; leave it out of the file instead.
- Options that take several values (`--track` for `modo-eval prefetch`, for example) take a list.
- An unknown key, a list for a single-value option, or a value of the wrong kind stops the run with a message
  naming the key. Wrong values (a `protocol` that does not exist, a non-number `seeds`) are reported by the usual
  option checks.
- YAML needs PyYAML (`pip install pyyaml`). A `.json` file needs nothing extra.

The file is turned into the equivalent flags before the run starts. The result's `summary.command` therefore
records the resolved options as flags, and `modo-eval reproduce RESULT.json` reruns a config run like any other.
A config file and the same options typed as flags give identical result files (apart from the run time);
`tests/test_run_config.py` checks this.
