from __future__ import annotations
import pathlib
from pathlib import Path
import typer
from rich.console import Console
from rich.panel import Panel
from .graph import build_graph
import os

app = typer.Typer(add_completion=False)
console = Console()
ROOT = pathlib.Path("AnBProtocol")

ADVERSARY_MODEL_ACTIVE_PATH = Path(__file__).resolve().parent / "adversaryModel" / "active.txt"
ADVERSARY_MODEL_PASSIVE_PATH = Path(__file__).resolve().parent / "adversaryModel" / "passive.txt"

@app.command()
def single(
    in_: Path = typer.Option(..., "--in", help="Path to protocol description .anb"),
    adv_: Path = typer.Option("P", "--adv", help="P: Passive Adversary or A: Active Adversary"),
    out: Path = typer.Option("out.txt", "--out", help="Output txt path"),
):
    text = in_.read_text(encoding="utf-8")
    if not text.strip():
        raise SystemExit("[protoflow] The input file is empty. Please provide a protocol description.")

    if adv_.stem.lower().strip() == "a":
        iniState = {"adversaryModel": ADVERSARY_MODEL_ACTIVE_PATH.read_text()}
        console.print("Adversary Type: [green]Active[/green]")
    else:
        iniState = {"adversaryModel": ADVERSARY_MODEL_PASSIVE_PATH.read_text()}
        console.print("Adversary Type: [green]Passive[/green]")
    graph = build_graph()
    iniState.update({"protocol": text})

    state = graph.invoke(iniState, config={"configurable": {"thread_id": in_.stem}})

    rendered = state['combined_output']


## simple output for text file
    if out.suffix.lower() != ".txt":
        out = out.with_suffix(".txt")
    out.write_text(rendered, encoding="utf-8")
    console.print(Panel.fit(f"Done. Wrote [bold]{out}[/bold]"))


@app.command()
def batch(
        dataset: Path = typer.Option(Path("dataset/anb"), "--dataset", help="Folder for protocols in alice and bob notation, input .anb files"),
        output: Path  = typer.Option(Path("output"), "--output", help="Folder to write security evaluation files for each protocol"),
        adv_: Path = typer.Option("P", "--adv", help="P: Passive Adversary or A: Active Adversary"),
        pattern: str  = typer.Option("*.anb", "--pattern", help="Inputs extensions"),
):
    """Process all files in a dataset folder and write .anb outputs to /output."""

    output.mkdir(parents=True, exist_ok=True)

    files = sorted(dataset.rglob(pattern))

    if not files:
        raise SystemExit(f"[protoflow] No files matching {pattern!r} under {dataset}")

    if adv_.stem.lower().strip() == "a":
        iniState = {"adversaryModel": ADVERSARY_MODEL_ACTIVE_PATH.read_text()}
        console.print("Adversary Type: [green]Active[/green]")
    else:
        iniState = {"adversaryModel": ADVERSARY_MODEL_PASSIVE_PATH.read_text()}
        console.print("Adversary Type: [green]Passive[/green]")

    for i, inp in enumerate(files, 1):
        try:
            text = inp.read_text(encoding="utf-8")
            if not text.strip():
                console.print(Panel.fit(f"Skip empty file: {inp}", border_style="yellow"))
                continue

            graph = build_graph()
            iniState.update({"protocol": text})

            state = graph.invoke(iniState, config={"configurable": {"thread_id": inp.stem}})

            rendered = state['combined_output']


            out_path = output/ (inp.stem + ".txt")
            out_path.write_text(rendered, encoding="utf-8")

            console.print(Panel.fit(f"[{i}/{len(files)}] Wrote [bold]{out_path}[/bold]", border_style="blue"))
        except Exception as e:
            console.print(Panel.fit(f"Error on {inp} -> {e}", border_style="red"))

if __name__ == "__main__":
    app()
