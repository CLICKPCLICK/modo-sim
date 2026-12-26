---
template: home.html
title: "Modo: can you trust a world model's opinion of your robot policy?"
description: Modo runs the same robot policies in MuJoCo physics and inside a learned world model, and checks whether the world model ranks them the way physics does. Open source, runs on a laptop CPU.
hide:
  - navigation
  - toc
---

<section class="mh-ch mh-ch--hero" id="start" data-chapter="hero" data-title="Start" markdown>

# Can you trust a world model's opinion of your robot policy?

<p class="mh-lead">Modo runs the same policies in MuJoCo physics and inside a learned world model, and checks whether the world model ranks them the way physics does.</p>

<div class="mh-actions" markdown>
[Score your world model](benchmark/index.md){ .md-button .md-button--primary } [Get started](getting-started.md){ .md-button }
</div>

<div class="mh-pip"><code>pip install modo-sim</code><button type="button" data-copy="pip install modo-sim" data-copy-label="Install command copied">Copy</button></div>

<p class="mh-note">On the table: the solid T-block is MuJoCo physics. The translucent one is what a world model imagines from the same start. Scroll to let time run.</p>

</section>

<section class="mh-ch" id="two-runs" data-chapter="two-runs" data-title="Same start, two runs" markdown>

## Same start, two runs

Modo runs the same policy from the same start twice: once in MuJoCo, once inside the world model. Both get the same first camera frames and the same actions. Only the world decides what happens next.

The line between the two blocks is the world model's error, measured live. Here it ends at <b data-bind="two.final_gap">16.1</b> cm: physics finishes the task (coverage <span data-bind="two.physics_final_coverage">1.00</span>), the world model imagines the block somewhere else (coverage <span data-bind="two.dream_final_coverage">0.00</span>).

<p class="mh-src" data-bind-text="two.source">ModoPushT-v0, start state 200001 (dev split), scripted planner, Fidelity Protocol 1.0 rollout, reference world model of clickpclick/modo-fidelity-kit with the same start frames and executed actions. Chosen because the two runs part clearly; median final gap over dev start states 200000-200019: 5.4 cm.</p>

<figure class="mh-still" markdown>
![Modo's tasks, each solved by its scripted expert](assets/modo_four_tasks.gif)
</figure>

</section>

<section class="mh-ch" id="rankings" data-chapter="rankings" data-title="Ten policies, two rankings" markdown>

## Ten policies, two rankings

One episode can go wrong. What matters for choosing a policy is the order. Modo scores ten policies on 80 start states, in physics and in the world model, and compares the two rankings.

**Spearman** asks whether the order is the same (1.0 = identical). **MMRV** asks how much true score the worst mistake costs: a swap of nearly equal policies matters little.

The best world model ranks this pool with Spearman <b data-bind="pol.spearman">0.988</b> and MMRV <b data-bind="pol.mmrv">0.0022</b>. It swaps <b data-bind="pol.n_swaps">1</b> pair, two Diffusion Policy checkpoints that physics scores almost the same.

<div class="mh-bars" data-bars aria-label="True and imagined score of each policy"></div>

<p class="mh-src" data-bind-text="pol.source">research/results/push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_v02_kaggle_run83d.json: Push-T mixed pool, 10 policies, 80 start states, Fidelity Protocol 1.0 rollout, world model trained with 20% expert data, training seed 2.</p>

</section>

<section class="mh-ch" id="verdicts" data-chapter="verdicts" data-title="Rankings right, verdicts wrong" markdown>

## Rankings right, verdicts wrong

Now look at single episodes. Each tile is one start state of the scripted planner: did the T reach the target, in physics and in the world model?

Over three training seeds, the best world model ranks policies with **Spearman 0.97 ± 0.02** but agrees with physics on single pass or fail episodes with **Cohen's kappa only 0.22 ± 0.04**, failing 69% of true successes (Protocol 1.0, 80 start states).

<div class="mh-tiles" data-tiles aria-label="Pass or fail per start state, physics and world model"></div>

<p class="mh-legend"><i class="is-pass"></i> pass in both <i class="is-fail"></i> fail in both <i class="is-ff"></i> physics passes, world model fails <i class="is-fp"></i> world model passes, physics fails</p>

So a world model can be a good judge of which policy is better and a poor judge of whether one episode worked. Modo reports both, next to the physics oracle: exact physics run through the same pipeline.

<p class="mh-src" data-bind-text="ver.source">Same result file, episodes of the scripted planner, pass = final coverage at least 0.95.</p>

</section>

<section class="mh-ch" id="tasks" data-chapter="tasks" data-title="Tasks" markdown>

## Every task, one API

Each task is a standard Gymnasium environment behind the same API: `gym.make`, `reset`, `step`.

| Task | Goal | Action |
| --- | --- | --- |
| `ModoPushT-v0` | Push a T-shaped block onto the target | 2 |
| `ModoPushL-v0` | The same with an L-shaped block | 2 |
| `ModoPushTPosts-v0` | Push-T between four fixed posts | 2 |
| `ModoPushU-v0` | A U-shaped block (pocket contacts) | 2 |
| `ModoPushTContact-v0` | Push-T with elliptic friction cones | 2 |
| `ModoPushTGoal-v0` | A random target pose at every reset | 2 |
| `ModoArmPushT-v0` | Push-T driven by an SO-ARM100 arm (experimental) | 2 |
| `ModoInsert-v0` | Push the T's stem into a tight slot (experimental) | 2 |
| `ModoPushTwo-v0` | Two T blocks onto two targets (experimental) | 2 |
| `ModoPickPlace-v1` | Lift a cube onto a platform and let go | 4 |

[All tasks](tasks.md)

</section>

<section class="mh-ch" id="command" data-chapter="command" data-title="One command" markdown>

## One command

Your world model needs two methods: `reset` takes the first frames and returns poses, `step` takes one action and returns the next pose.

```python
from modo_sim.bench.world_model_api import WorldModelAPI

class MyWorldModel(WorldModelAPI):
    def reset(self, frames, actions, states=None): ...  # -> (context, 6) poses
    def step(self, action): ...                          # -> (6,) next pose
```

Then one command runs the policies in physics and in your model, and lists the pairs your model puts in the wrong order:

<div class="mh-term" data-term>
<div class="mh-term__bar"><span></span><span></span><span></span><b>modo-eval --world-model kit</b><button type="button" data-copy="modo-eval --world-model kit" data-copy-label="Command copied">Copy</button></div>
<pre class="mh-term__out" data-term-out>
--8<-- "docs/assets/data/home_modo_eval.txt"
</pre>
</div>

<p class="mh-src">Real output of the quick track (a smoke test: 5 policies, 5 start states) with the kit's reference world model, on one CPU, trimmed only of download progress lines.</p>

</section>

<section class="mh-ch" id="open" data-chapter="open" data-title="Open and free" markdown>

## Open, free, reproducible

- Runs on a laptop CPU, or free Kaggle and Colab GPUs. The compute bill so far: ₹0.
- Every number on this page links to the run file that made it: [research/results](https://github.com/CLICKPCLICK/modo-sim/tree/main/research/results).
- A Diffusion Policy trained only on demos imagined in a world model succeeds on 81% of unseen MuJoCo seeds, against 86% from real demos (one run).
- Code on [GitHub](https://github.com/CLICKPCLICK/modo-sim), package on [PyPI](https://pypi.org/project/modo-sim/), models and data on [Hugging Face](https://huggingface.co/clickpclick), listed on Gymnasium's [third-party environments](https://gymnasium.farama.org/environments/third_party_environments/) page, DOI [10.5281/zenodo.24980992](https://doi.org/10.5281/zenodo.24980992).

</section>

<section class="mh-ch mh-ch--end" id="next" data-chapter="next" data-title="Next step" markdown>

## Next step

<div class="mh-links" markdown>
[Get started](getting-started.md)
[Read the results](benchmark/results.md)
[Submit to the leaderboard](benchmark/submit.md)
</div>

### Get updates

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

### Cite

```bibtex
@software{yadav2026modo,
  author  = {Yadav, Priyanshu},
  title   = {Modo: An Open Simulator for Checking Whether Robot World Models Rank Policies Like Physics},
  year    = {2026},
  url     = {https://github.com/CLICKPCLICK/modo-sim},
  doi     = {10.5281/zenodo.24980992}
}
```

Created and maintained by **Priyanshu Yadav** ([@CLICKPCLICK](https://github.com/CLICKPCLICK)).

</section>
