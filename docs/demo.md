# Demo: world model vs physics

The same policy pushes the T-block twice from the same start: in real MuJoCo physics (left) and inside Modo World Model v0 (right), where every observation the policy gets is the world model's own prediction. Pick a policy and a start seed.

<iframe src="https://clickpclick-modo-world-model-vs-physics.static.hf.space/index.html" title="Modo demo: world model vs physics" class="modo-demo-frame" loading="lazy" allow="fullscreen"></iframe>

[Open full screen](https://huggingface.co/spaces/clickpclick/modo-world-model-vs-physics){ .md-button } [Share this demo](share.md#embed-the-demo){ .md-button }

Open it full screen on [Hugging Face](https://huggingface.co/spaces/clickpclick/modo-world-model-vs-physics). To run any seed yourself, see its [source](https://github.com/CLICKPCLICK/modo-website/tree/main/spaces/demo_space).

## The world model in your browser (ONNX)

`scripts/export_onnx.py` writes World Model v0 (the kit's reference model) as four ONNX graphs: encoder, dynamics,
pose probe and decoder. A static page can then run it with onnxruntime-web, without Python or a server. The script
runs each graph with onnxruntime and compares it with PyTorch. The largest difference is written to
`manifest.json`, and the export fails above 1e-4.

```bash
pip install -e ".[onnx]"
python scripts/export_onnx.py --out onnx_kit --episodes 3
```

`--episodes` also writes `episodes.json`: recorded planner episodes with their four context frames, their actions,
the true MuJoCo poses and the poses PyTorch imagines. The page replays the actions inside the ONNX world model,
draws the imagined episode next to recorded physics and checks its own rollout against PyTorch's. The page itself
lives in the website repository (`spaces/onnx_demo/`). It is a simplified 2-D view: the physics side is drawn from
recorded poses, not simulated in the browser.

