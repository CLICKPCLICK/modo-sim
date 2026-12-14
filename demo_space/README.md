# Modo demo: world model vs physics

Runs one policy from one start seed twice, in real MuJoCo physics and inside Modo World Model v0,
and shows both side by side with their target-coverage curves.

* `app.py`: the interactive version (Gradio). Run it locally with any policy and seed:

  ```bash
  pip install -r demo_space/requirements.txt gradio
  python demo_space/app.py
  ```

* `build_static.py`: pre-computes a fixed set of runs into `docs/demo/` (videos plus `runs.json`).
* `static/`: the page published as the free Hugging Face Space
  [`clickpclick/modo-world-model-vs-physics`](https://huggingface.co/spaces/clickpclick/modo-world-model-vs-physics).
  It loads the pre-computed runs from this repository.
