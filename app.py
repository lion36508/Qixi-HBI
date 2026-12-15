"""Interactive Gradio UI for the synthetic QIXI-HBI world."""
from __future__ import annotations
import json
from pathlib import Path
import gradio as gr
from src.qixi import QixiBrain, SpatialLifeWorld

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
              "permanent": brain.memory.stats()}
    internal = {"lifecycle": brain.lifecycle.mode, "thought_ticks": brain.thought.last_ticks,
                "affect": brain.affect.state.__dict__,
                "spiking": brain.last_result.get("spiking", {}),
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


with gr.Blocks(title="QIXI-HBI — Cognitive Architecture") as demo:
    gr.Markdown("# QIXI-HBI\nSynthetic 2D cognitive architecture prototype — not AGI or a physical robot.")
    with gr.Row():
        action = gr.Dropdown(["OBSERVE", "MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W",
                              "INSPECT", "TEST", "HELP_PARTNER", "REST", "WAIT"],
                             value="OBSERVE", label="World action")
        step = gr.Button("Execute cognitive step", variant="primary")
        sleep = gr.Button("Sleep / consolidate")
        swap = gr.Button("Swap external database")
    with gr.Row():
        world_out = gr.Code(label="World state", language="json")
        memory_out = gr.Code(label="Working / episodic / permanent memory", language="json")
        internal_out = gr.Code(label="Thought / affect / spiking", language="json")
    step.click(act, inputs=[action], outputs=[world_out, memory_out, internal_out])
    sleep.click(sleep_cycle, outputs=[world_out, memory_out, internal_out])
    swap.click(swap_database, outputs=[world_out, memory_out, internal_out])
    gr.Markdown("## Grounded Q&A")
    question = gr.Textbox(label="Question about stored experience")
    answer = gr.Code(label="Answer or honest abstention", language="json")
    question.submit(ask, inputs=[question], outputs=[answer])
    gr.Markdown("Research prototype only. Hardware energy and cognition claims need separate experiments.")

if __name__ == "__main__":
    demo.launch()
