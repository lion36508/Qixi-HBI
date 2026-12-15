"""Interactive Gradio UI for QIXI-HBI's synthetic world and 3D brain."""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import plotly.graph_objects as go

from src.qixi_legacy import QixiBrain, SpatialLifeWorld

DATA = Path("artifacts/space_demo")
DATA.mkdir(parents=True, exist_ok=True)
brain = QixiBrain(DATA / "memory.sqlite3")
world = SpatialLifeWorld(width=8, height=8, start=(0, 0), object_position=(1, 0),
                         partner_position=(0, 1), flip_at=60)


def render() -> tuple[str, str, str]:
    state = {"world": world.snapshot(), "observation": world.observe(),
             "last_event": brain.last_result.get("event", {})}
    memory = {"working": brain.working.snapshot(),
              "episodic": [{"id": e.event_id, "strength": e.strength, "content": e.content}
                           for e in brain.episodic.recall(10)],
              "permanent": brain.memory.stats(),
              "semantic_nodes": brain.memory.semantic_nodes(40)}
    internal = {"lifecycle": brain.lifecycle.mode, "thought_ticks": brain.thought.last_ticks,
                "affect": brain.affect.state.__dict__,
                "spiking": brain.last_result.get("spiking", {}),
                "cortical_cube": brain.cortex.telemetry(),
                "safety_bypass": brain.safety.SAFETY_BYPASS}
    return tuple(json.dumps(v, ensure_ascii=False, indent=2) for v in (state, memory, internal))


def act(action: str) -> tuple[str, str, str]:
    brain.step(world, action)
    return render()


def sleep_cycle() -> tuple[str, str, str]:
    brain.sleep()
    return render()


def swap_database() -> tuple[str, str, str]:
    brain.swap_database(DATA / f"swapped_{world.step_count}.sqlite3")
    return render()


def ask(question: str) -> str:
    return json.dumps(brain.answer_from_experience(question), ensure_ascii=False, indent=2)


def render_3d() -> tuple[go.Figure, go.Figure]:
    points = brain.cortex.cube_points()
    cube = go.Figure()
    zone_labels = {
        0: "Sensory face",
        1: "Reasoning core",
        2: "Planner / affect lobes",
        3: "Memory interface",
        4: "Other lattice cells",
    }
    zone_colors = {
        0: "#4C9BE8", 1: "#3AB795", 2: "#E2A64B",
        3: "#9D7CE0", 4: "#8A929D",
    }
    for zone_id, zone_name in zone_labels.items():
        indices = [i for i, value in enumerate(points["zone"]) if value == zone_id]
        cube.add_trace(go.Scatter3d(
            x=[points["x"][i] for i in indices],
            y=[points["y"][i] for i in indices],
            z=[points["z"][i] for i in indices],
            mode="markers", name=zone_name,
            marker={"size": 4, "color": zone_colors[zone_id], "opacity": 0.35},
            hovertemplate="x=%{x}, y=%{y}, z=%{z}<extra>" + zone_name + "</extra>",
        ))
    active_indices = [i for i, active in enumerate(points["active"]) if active]
    if active_indices:
        cube.add_trace(go.Scatter3d(
            x=[points["x"][i] for i in active_indices],
            y=[points["y"][i] for i in active_indices],
            z=[points["z"][i] for i in active_indices],
            mode="markers", name="Firing voxels",
            marker={"size": 8, "color": "#FF4D5A", "symbol": "diamond"},
            hovertemplate="Active voxel (%{x}, %{y}, %{z})<extra></extra>",
        ))
    cube.update_layout(
        title=f"3D Cortical Cube — {brain.cortex.last_active_columns} active columns / tick",
        scene={"xaxis_title": "X", "yaxis_title": "Y", "zaxis_title": "Z",
               "aspectmode": "cube"},
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={"orientation": "h"},
    )

    semantic = go.Figure()
    nodes = brain.memory.semantic_nodes(300)
    for kind, color in (("fact", "#4C9BE8"), ("rule", "#E2A64B")):
        chosen = [node for node in nodes if node["kind"] == kind]
        if not chosen:
            continue
        semantic.add_trace(go.Scatter3d(
            x=[node["mx"] for node in chosen],
            y=[node["my"] for node in chosen],
            z=[node["mz"] for node in chosen],
            text=[f'{node["kind"]}: {node["label"]}<br>confidence={node["confidence"]:.3f}'
                  for node in chosen],
            mode="markers", name=f"{kind.title()} nodes",
            marker={"size": 7, "color": color, "symbol": "circle"},
            hovertemplate="%{text}<br>(%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>",
        ))
    semantic.update_layout(
        title="3D Semantic Memory — Valence × Certainty × Domain",
        scene={"xaxis_title": "mx — stakes / valence",
               "yaxis_title": "my — certainty / verification",
               "zaxis_title": "mz — domain / context",
               "xaxis": {"range": [-1, 1]}, "yaxis": {"range": [-1, 1]},
               "zaxis": {"range": [-1, 1]}, "aspectmode": "cube"},
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        legend={"orientation": "h"},
    )
    return cube, semantic


with gr.Blocks(title="QIXI-HBI — 3D Cognitive Architecture") as demo:
    gr.Markdown(
        "# QIXI-HBI\n"
        "Synthetic cognitive-architecture prototype with a live 3D cortical lattice "
        "and 3D semantic memory. Not AGI or a physical robot."
    )
    with gr.Tab("Live World & Memory"):
        with gr.Row():
            action = gr.Dropdown(
                ["OBSERVE", "MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W",
                 "INSPECT", "TEST", "HELP_PARTNER", "REST", "WAIT"],
                value="OBSERVE", label="World action"
            )
            step = gr.Button("Execute cognitive step", variant="primary")
            sleep = gr.Button("Sleep / consolidate")
            swap = gr.Button("Swap external database")
        with gr.Row():
            world_out = gr.Code(label="World state", language="json")
            memory_out = gr.Code(label="Working / episodic / permanent memory", language="json")
            internal_out = gr.Code(label="Thought / affect / cortical activity", language="json")
        step.click(act, inputs=[action], outputs=[world_out, memory_out, internal_out])
        sleep.click(sleep_cycle, outputs=[world_out, memory_out, internal_out])
        swap.click(swap_database, outputs=[world_out, memory_out, internal_out])
        gr.Markdown("## Grounded Q&A")
        question = gr.Textbox(label="Question about stored experience")
        answer = gr.Code(label="Answer or honest abstention", language="json")
        question.submit(ask, inputs=[question], outputs=[answer])
    with gr.Tab("3D Brain & Memory Inspector"):
        gr.Markdown(
            "The first plot shows the 8×8×8 cortical lattice and firing columns. "
            "The second plot uses a separate semantic coordinate system: mx=stakes, "
            "my=certainty, mz=domain."
        )
        refresh = gr.Button("Refresh 3D views", variant="primary")
        with gr.Row():
            cortical_view = gr.Plot(label="3D Cortical Brain Cube")
            semantic_view = gr.Plot(label="3D Semantic Memory")
        refresh.click(render_3d, outputs=[cortical_view, semantic_view])
    gr.Markdown(
        "Research prototype only. Spike sparsity is not measured battery savings; "
        "semantic-neighbour latency depends on device and data size."
    )

if __name__ == "__main__":
    demo.launch()
