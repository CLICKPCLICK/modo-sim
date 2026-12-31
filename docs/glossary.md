# Glossary

Short explanations of the words used in these docs, for readers who are new to robot learning or to world models. Common questions are answered on the [FAQ](faq.md).

**Policy.** The controller of the robot: a function that takes what the robot observes and returns the next action. In Modo a policy can be a Diffusion Policy checkpoint, a behaviour-cloning network, the scripted planner, or the `random` and `hold` references. See [Baselines](baselines.md).

**Policy family.** Policies made the same way, for example all Diffusion Policy checkpoints, or the scripted planner at several noise levels. A world model can be biased for one family and not another, so the benchmark mixes families on its mixed tracks. See [Tracks](benchmark/index.md#tracks).

**World model.** A learned simulator: a network that predicts what happens next from past observations and an action. Modo's own is [World Model v0](world-model.md). The question Modo asks is whether a world model can stand in for physics when you compare policies.

**Physics (ground truth).** The MuJoCo simulation. Every policy is also run in physics, from the same start states, and those scores are the truth the world model is compared with.

**Open loop and closed loop.** Open loop: the world model replays a fixed list of actions that were recorded earlier, so its mistakes do not change what the policy does. Closed loop: the policy looks at the world model's predictions and chooses its next action from them, so mistakes can grow. The Fidelity Benchmark runs closed loop, because that is how a world model is used to evaluate a policy.

**Start state (seed).** The random position of the pusher and the block at the start of an episode, set by an integer seed. Every policy and every world model is scored on the same start states, so differences come from the models and not from luck. "50 seeds" means 50 start states. See [Seeds](benchmark/index.md#seeds).

**Training seed.** A different meaning of seed: the random number that starts the training of a world model. Results quoted as "3 seeds, mean ± std" come from three world models trained the same way with different training seeds.

**Coverage.** How much of the target outline the block covers, from 0 to 1. A Push-T episode is scored by its coverage at the end.

**Physics oracle.** A world model that is not learned: it runs MuJoCo from the true state, but the policy sees it through the same interface as any world model. It shows the best score the benchmark allows. It is not exactly 1, because policies inside any world model see velocities estimated from poses. See [The two numbers](benchmark/index.md#the-two-numbers) and [Verdict ceiling](benchmark/metrics.md#verdict-ceiling-benchmarkschaos_mergepy).

**Frozen world.** The worst reference: a world model in which nothing ever moves. Every policy gets the same score, so its rank correlation is undefined. See [Ranking metrics](benchmark/metrics.md#ranking-metrics-one-value-per-result).

**Spearman.** Rank correlation between the policy scores in physics and in the world model, from −1 to 1. It is 1 when the world model orders the policies exactly as physics does. Tied scores get their average rank.

**MMRV (mean maximum rank violation).** Lower is better, 0 is perfect. When the world model puts two policies in the wrong order, MMRV measures how far apart they really are, so swapping two almost equal policies costs little and ranking a weak policy above a strong one costs a lot.

**Coverage gap.** The average difference between a policy's score in physics and in the world model. A model can rank policies well and still score all of them too low or too high; the gap shows that bias.

**Episode verdict.** Whether one episode passes (coverage at least 0.95) or fails, in physics and in imagination. Comparing verdicts episode by episode shows errors that a mean hides. See [Episode verdicts](benchmark/index.md#episode-verdicts).

**False pass and false fail.** A false pass is an episode that passes in the world model and fails in physics. A false fail is the reverse. See [Episode verdicts](benchmark/metrics.md#episode-verdicts-summaryverdicts).

**Kappa (Cohen's kappa).** Agreement of episode verdicts beyond what chance would give: 1 is perfect, 0 is chance. See [Episode verdicts](benchmark/metrics.md#episode-verdicts-summaryverdicts).

**Protocol 1.0.** The current benchmark rules and the default of `modo-eval`: which tasks, physics build, control step, action conversion, horizon and start states are used, and how the world model takes over from physics. Two results can be compared only when both use it. See [Fidelity Protocol 1.0](benchmark/protocol.md).

**Hand-over.** The moment the episode moves from physics into the world model. The model receives the first real frames and the actions between them, and the policy keeps running without a restart, so it continues the same episode. See [One episode, step by step](benchmark/protocol.md#one-episode-step-by-step).

**Context frames.** The first `K` real frames the world model receives at the hand-over (`K` is set by the model; World Model v0 uses 4). After them the model only sees its own predictions. See [One episode, step by step](benchmark/protocol.md#one-episode-step-by-step).

**Protocol version.** The exact rules of a benchmark run, such as how the world model gets its first frames and how actions are passed. Results from different protocol versions should not be compared directly. See [Protocol versions](benchmark/index.md#protocol-versions).

**Locked test start states.** A separate set of start seeds (900000 to 999999) kept for final checks. They open only with `--split test --log-test-use "<reason>"`, and every use is written to `research/results/TEST_SEED_LOG.md`, so nobody can tune a model on them. Ordinary runs use the dev seeds from 200000. See [What is fixed](benchmark/protocol.md#what-is-fixed).

**Core metrics.** The ranking metrics computed without the two trivial anchors `random` and `hold`, which any model ranks last almost for free. Quote the core numbers when you report a ranking. See [What to report first](benchmark/metrics.md#what-to-report-first).

**Track.** A fixed benchmark setting: a task, a policy pool, a number of start states and a horizon, for example the Push-T GPU track. See [Tracks](benchmark/index.md#tracks).

**Horizon.** The number of steps a benchmark episode runs. The Push-T tracks use 150 steps of 20 ms (3 s); an environment episode is 300 steps long.

**Replay error.** The distance between the block in physics and in the world model after replaying the same actions open loop for 50 or 100 steps, in centimetres.
