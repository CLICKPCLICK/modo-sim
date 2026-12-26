---
description: Links, QR codes, a badge and ready-made text for sharing Modo in a talk, a poster, a README or a post.
---

# Share Modo

Everything you need to point people to Modo: in a talk, on a poster, in your README or in a post.

## Links and QR codes

<div class="modo-qr">
<figure><img src="../assets/qr-site.svg" alt="QR code for the Modo website"><figcaption>Website</figcaption></figure>
<figure><img src="../assets/qr-github.svg" alt="QR code for the modo-sim GitHub repository"><figcaption>GitHub</figcaption></figure>
<figure><img src="../assets/qr-demo.svg" alt="QR code for the Modo demo"><figcaption>Live demo</figcaption></figure>
</div>

| What | Link | |
| --- | --- | --- |
| Website | `https://clickpclick.github.io/modo-website/` | <button class="modo-copy" type="button" data-copy="https://clickpclick.github.io/modo-website/" data-copy-label="Link copied">Copy</button> |
| Code | `https://github.com/CLICKPCLICK/modo-sim` | <button class="modo-copy" type="button" data-copy="https://github.com/CLICKPCLICK/modo-sim" data-copy-label="Link copied">Copy</button> |
| Demo | `https://clickpclick.github.io/modo-website/demo/` | <button class="modo-copy" type="button" data-copy="https://clickpclick.github.io/modo-website/demo/" data-copy-label="Link copied">Copy</button> |
| DOI | `10.5281/zenodo.24980992` | <button class="modo-copy" type="button" data-copy="https://doi.org/10.5281/zenodo.24980992" data-copy-label="DOI link copied">Copy</button> |

Right-click a QR code and save it to put it on a slide or a poster; they are SVG, so they stay sharp at any size.

## Badge for your README

If your world model or policy was evaluated on Modo, add this badge:

[![Evaluated on Modo](https://img.shields.io/badge/evaluated%20on-Modo%20Fidelity%20Benchmark-3f51b5)](https://clickpclick.github.io/modo-website/)

```markdown
[![Evaluated on Modo](https://img.shields.io/badge/evaluated%20on-Modo%20Fidelity%20Benchmark-3f51b5)](https://clickpclick.github.io/modo-website/)
```

### A badge with your own number

`scripts/make_badge.py` turns your result file into a badge, written as a local SVG (no badge service involved):

```bash
python scripts/make_badge.py my_result.json --out modo_badge.svg                     # "worth N physics episodes"
python scripts/make_badge.py my_result.json --metric spearman --out modo_badge.svg   # core Spearman
```

Commit the SVG next to your README and link it to your result file, e.g.
`[![Modo](modo_badge.svg)](link-to-your-result.json)`. The number comes only from the result file; if the file has
no physics-episode equivalent (older runs), the script says so and you can use `--metric spearman`.

## Embed the demo

Put the world-model-vs-physics demo on your own page or blog:

```html
<iframe src="https://clickpclick-modo-world-model-vs-physics.static.hf.space/index.html"
        title="Modo demo: world model vs physics" loading="lazy"
        style="width:100%;height:1500px;border:0;border-radius:8px"></iframe>
```

## Text for a post

<div id="modo-post-short" markdown>
Does a learned world model rank robot policies the way physics does? Modo is an open MuJoCo simulator and benchmark that checks exactly that. Free, pip-installable, every number traceable: https://clickpclick.github.io/modo-website/
</div>

<button class="modo-copy" type="button" data-copy-from="modo-post-short" data-copy-label="Post text copied">Copy post text</button>

To cite Modo in a paper, see [Cite and license](cite.md).
