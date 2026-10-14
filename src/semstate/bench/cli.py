"""CLI for the SemState benchmark.

PLAN.md section 3: semstate-bench = semstate.bench.cli:app
Commands: gen, tune, run, report
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

from semstate.config import Config

app = typer.Typer(help="SemState benchmark CLI")
logger = logging.getLogger(__name__)


@app.command()
def gen(
    config: str = typer.Option("configs/main.yaml", help="Config YAML file"),
    output: str = typer.Option("data/synthetic", help="Output directory"),
) -> None:
    """Generate benchmark dataset."""
    cfg = Config.from_yaml(config)

    from semstate.bench.generator import generate_dataset, split_dataset

    logger.info("Generating %d sessions with seed %d...", 300, cfg.seed)
    sessions = generate_dataset(base_seed=cfg.seed, n_sessions=300)
    dev, test = split_dataset(sessions)

    out_path = Path(output)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save sessions
    for split_name, split_sessions in [("dev", dev), ("test", test)]:
        split_dir = out_path / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        for session in split_sessions:
            session_file = split_dir / f"{session.session_id}.json"
            with open(session_file, "w") as f:
                json.dump({
                    "session_id": session.session_id,
                    "seed": session.seed,
                    "turns": session.turns,
                    "gold_items": [
                        {
                            "item_id": g.item_id,
                            "type": g.type,
                            "text": g.text,
                            "slots": g.slots,
                            "polarity": g.polarity,
                            "active_from": g.active_from,
                            "superseded_at": g.superseded_at,
                            "superseded_kind": g.superseded_kind,
                        }
                        for g in session.gold_items
                    ],
                    "gold_diffs": [
                        {
                            "turn_idx": gd.turn_idx,
                            "type": gd.type,
                            "target_gold_id": gd.target_gold_id,
                        }
                        for gd in session.gold_diffs
                    ],
                    "probes": [
                        {
                            "kind": p.kind,
                            "request": p.request,
                            "turn_idx": p.turn_idx,
                            "gold_actions": [a.to_dict() for a in p.gold_actions],
                        }
                        for p in session.probes
                    ],
                    "tags": session.tags,
                    "params": session.params,
                }, f, indent=2)

    logger.info("Generated %d dev, %d test sessions in %s", len(dev), len(test), output)
    typer.echo(f"✓ Generated {len(dev)} dev + {len(test)} test sessions")


@app.command()
def tune(
    config: str = typer.Option("configs/dev_tuning.yaml", help="Dev tuning config"),
) -> None:
    """Tune thresholds on dev split."""
    cfg = Config.from_yaml(config)
    typer.echo(f"Tuning thresholds on dev split (seed={cfg.seed})...")
    typer.echo("⚠ Threshold tuning requires running the full pipeline. Use 'make tune'.")


@app.command()
def run(
    config: str = typer.Option("configs/main.yaml", help="Config YAML file"),
) -> None:
    """Run full benchmark on test split."""
    cfg = Config.from_yaml(config)
    typer.echo(f"Running benchmark (run_id={cfg.run_id}, split={cfg.data.split})...")

    from semstate.bench.generator import generate_dataset, split_dataset
    from semstate.bench.runner import run_benchmark
    from semstate.index.embedder import StubEmbedder
    from semstate.llm import StubLLMClient, CachedLLM

    # Generate data
    sessions = generate_dataset(base_seed=cfg.seed)
    dev, test = split_dataset(sessions)
    target = test if cfg.data.split == "test" else dev

    # Build clients (stub for now)
    llm_client = StubLLMClient()
    llm = CachedLLM(llm_client, cache_path=cfg.models.cache_path)
    embedder = StubEmbedder()

    output_dir = f"results/runs/{cfg.run_id}"
    metrics = run_benchmark(target, cfg, llm=llm, embedder=embedder, output_dir=output_dir)

    typer.echo(f"✓ Completed {len(metrics)} session×system evaluations")
    typer.echo(f"  Results in {output_dir}/")


@app.command()
def report(
    config: str = typer.Option("configs/main.yaml", help="Config YAML file"),
) -> None:
    """Generate tables and figures from results."""
    cfg = Config.from_yaml(config)
    results_dir = Path(f"results/runs/{cfg.run_id}")

    if not results_dir.exists():
        typer.echo("❌ No results found. Run 'make run' first.")
        raise typer.Exit(1)

    from semstate.bench.stats import generate_tables
    from semstate.bench.plots import generate_figures

    typer.echo("Generating tables...")
    generate_tables(results_dir)

    typer.echo("Generating figures...")
    generate_figures(results_dir)

    typer.echo(f"✓ Report generated in {results_dir}/")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app()
