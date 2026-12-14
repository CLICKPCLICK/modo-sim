# Demo: world model vs physics

The same policy pushes the T-block twice from the same start: in real MuJoCo physics (left) and inside Modo World Model v0 (right), where every observation the policy gets is the world model's own prediction. Pick a policy and a start seed.

<iframe src="https://clickpclick-modo-world-model-vs-physics.static.hf.space/index.html" title="Modo demo: world model vs physics" style="width:100%;height:1500px;border:0;border-radius:8px" loading="lazy"></iframe>

Open it full screen on [Hugging Face](https://huggingface.co/spaces/clickpclick/modo-world-model-vs-physics). To run any seed yourself: `python demo_space/app.py` ([source](https://github.com/CLICKPCLICK/modo-sim/tree/main/demo_space)).
