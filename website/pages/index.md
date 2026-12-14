---
hide:
  - navigation
---

# Modo

**Does a learned world model rank robot policies the way physics does?**

Modo is a free, open-source MuJoCo simulator for robot learning, with a benchmark that answers that question. It ships three pushing tasks behind a standard Gymnasium API, learned world models for each, and the **Modo Fidelity Benchmark**: run the same policies in real physics and inside a world model, and check whether the world model orders them the same way.

![Modo's three tasks: Push-T, Push-L and Push-T with posts](assets/modo_three_tasks.gif)

[Try the demo](demo.md){ .md-button .md-button--primary } [Get started](start.md){ .md-button } [Leaderboard](leaderboard.md){ .md-button } [GitHub](https://github.com/CLICKPCLICK/modo-sim){ .md-button }

```bash
pip install modo-sim
```

## Results so far

| What | Result |
| --- | --- |
| Tasks | `ModoPushT-v0`, `ModoPushL-v0`, `ModoPushTPosts-v0` |
| Best learned world model (Push-T, 10-policy pool) | Spearman 0.98 ± 0.01, MMRV 0.010 ± 0.005 against MuJoCo, over three training seeds |
| Training policies inside the world model | a Diffusion Policy trained only on imagined demos succeeds on 81% of unseen MuJoCo seeds, vs 86% from real demos |
| Diffusion Policy baseline (Push-T) | 92% success on 100 unseen seeds |

Everything was trained on free compute (a laptop CPU, free Kaggle and Colab GPUs). Code, datasets and models are open: [GitHub](https://github.com/CLICKPCLICK/modo-sim), [Hugging Face](https://huggingface.co/clickpclick), [PyPI](https://pypi.org/project/modo-sim/), DOI [10.5281/zenodo.24980992](https://doi.org/10.5281/zenodo.24980992).

## Get updates

New tasks, results and the paper, by email. No spam; a few emails a year.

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
