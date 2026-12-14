---
hide:
  - navigation
  - toc
---

# Modo

<p class="modo-lead">Does a learned world model rank robot policies the way physics does?</p>

Modo is a free, open-source MuJoCo simulator for robot learning. It ships three pushing tasks behind a standard Gymnasium API, learned world models for each, and the **Modo Fidelity Benchmark**: run the same policies in real physics and inside a world model, and check whether the world model puts them in the same order.

[Try the demo](demo.md){ .md-button .md-button--primary } [Get started](getting-started.md){ .md-button } [Leaderboard](benchmark/leaderboard.md){ .md-button } [Submit a result](benchmark/submit.md){ .md-button }

```bash
pip install modo-sim
```

![Modo's three tasks: Push-T, Push-L and Push-T with posts](assets/modo_three_tasks.gif)

## Find what you need

<div class="grid cards" markdown>

-   **I want to use the simulator**

    ---

    Install, run your first episode, train a policy with any Gymnasium library.

    [Get started](getting-started.md) · [Tasks](tasks.md) · [Datasets](datasets.md)

-   **I have a world model to test**

    ---

    Score it against MuJoCo in one command, then add it to the leaderboard.

    [How the benchmark works](benchmark/index.md) · [Leaderboard](benchmark/leaderboard.md) · [Submit](benchmark/submit.md)

-   **I want the research results**

    ---

    What world models get right and wrong, with every number traceable to a run.

    [Benchmark results](benchmark/results.md) · [World Model v0](world-model.md) · [Baselines](baselines.md)

-   **I want to contribute**

    ---

    Small, well-described issues for first-time contributors; everything runs on a laptop CPU.

    [Contribute](community.md) · [Good first issues](https://github.com/CLICKPCLICK/modo-sim/labels/good%20first%20issue)

</div>

## Results at a glance

| What | Result |
| --- | --- |
| Tasks | `ModoPushT-v0`, `ModoPushL-v0`, `ModoPushTPosts-v0` |
| Best learned world model (Push-T, mixed-family track) | Spearman 0.98 ± 0.01, MMRV 0.010 ± 0.005 against MuJoCo, over three training seeds |
| Training a policy inside the world model | a Diffusion Policy trained only on imagined demos succeeds on 81% of unseen MuJoCo seeds, vs 86% from real demos |
| Diffusion Policy baseline (Push-T) | 92% success on 100 unseen seeds |

Everything was trained on free compute: a laptop CPU and free Kaggle and Colab GPUs. Code, datasets and models are open on [GitHub](https://github.com/CLICKPCLICK/modo-sim), [Hugging Face](https://huggingface.co/clickpclick) and [PyPI](https://pypi.org/project/modo-sim/). DOI: [10.5281/zenodo.24980992](https://doi.org/10.5281/zenodo.24980992).

## Get updates

New tasks, results and the paper, by email. A few emails a year.

<form action="https://send.pageclip.co/TqtYKQxfneMQpcnae4pwBrDZcfe81Ahu/leaderboard-submission" class="pageclip-form modo-form modo-form--inline" method="post">
  <input type="hidden" name="form_type" value="updates">
  <label>Email <input type="email" name="email" required></label>
  <label>You are
    <select name="role">
      <option>Student</option>
      <option>Researcher</option>
      <option>Engineer</option>
      <option>Other</option>
    </select>
  </label>
  <button type="submit" class="pageclip-form__submit md-button md-button--primary"><span>Subscribe</span></button>
</form>

Created and maintained by **Priyanshu Yadav** ([@CLICKPCLICK](https://github.com/CLICKPCLICK)).
