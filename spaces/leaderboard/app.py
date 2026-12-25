# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Modo leaderboard Space: one table per track, the scores and files behind every row."""

from __future__ import annotations

import gradio as gr

from leaderboard_data import REPO, Leaderboard

LB = Leaderboard()


def details(track: str, label: str):
    row = LB.row_labels(track).index(label)
    return LB.scores(track, row), LB.links(track, row)


with gr.Blocks(title="Modo Fidelity Benchmark leaderboard") as demo:
    gr.Markdown(
        "# Modo Fidelity Benchmark leaderboard\n"
        "Does a learned world model rank robot policies the way MuJoCo physics does? Each table compares a world "
        "model's imagined scores with physics; the **physics oracle** row is the best any model can score in the "
        f"same pipeline. Numbers are computed from the result files exactly as in [LEADERBOARD.md]({REPO}/blob/main/"
        f"benchmarks/LEADERBOARD.md). How to submit: [modo-sim]({REPO}#score-your-own-world-model)."
    )
    for track in LB.tracks():
        with gr.Tab(LB.title(track)):
            gr.Markdown(LB.markdown(track))
            labels = LB.row_labels(track)
            choice = gr.Dropdown(labels, value=labels[0], label="Show the per-policy scores behind a row")
            table = gr.Dataframe(headers=["file", "policy", "physics", "world model", "gap"], interactive=False,
                                 wrap=True)
            files = gr.Markdown()
            name = gr.State(track)
            choice.change(lambda lab, t: _rows(t, lab), [choice, name], [table, files])
            demo.load(lambda t=track, lab=labels[0]: _rows(t, lab), None, [table, files])


def _rows(track: str, label: str):
    scores, links = details(track, label)
    return [[s["file"], s["policy"], s["physics"], s["world model"], s["gap"]] for s in scores], links


if __name__ == "__main__":
    demo.launch()
