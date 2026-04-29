import click


@click.group()
@click.version_option(package_name="vla-serve")
def cli():
    """vla-serve: High-performance VLA serving for robotics."""
    pass


@cli.command()
@click.option("--model", required=True, help="Model name or path (e.g. openvla/openvla-7b)")
@click.option("--device", default="cuda", help="Device to run on (cuda, cpu)")
@click.option("--precision", default="fp16", type=click.Choice(["fp32", "fp16", "bf16", "int8", "int4"]))
@click.option("--num-iters", default=100, help="Number of benchmark iterations")
@click.option("--warmup", default=10, help="Number of warmup iterations")
@click.option("--image-size", default="224,224", help="Input image size (H,W)")
@click.option("--output", default=None, help="Save results to JSON file")
@click.option("--baseline", default=None, help="Baseline results JSON for comparison")
def benchmark(model, device, precision, num_iters, warmup, image_size, output, baseline):
    """Run latency and throughput benchmarks on a VLA model."""
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    import json

    console = Console()

    h, w = [int(x) for x in image_size.split(",")]

    console.print(f"\n[bold]Loading model:[/bold] {model}")
    console.print(f"[bold]Device:[/bold] {device}  [bold]Precision:[/bold] {precision}\n")

    with console.status("Loading model..."):
        from vlaserve import load_model
        m = load_model(model, device=device, dtype=_precision_to_dtype(precision))

    with console.status(f"Running benchmark ({warmup} warmup + {num_iters} iters)..."):
        from vlaserve.benchmark.runner import benchmark_model
        result = benchmark_model(m, num_iters=num_iters, warmup=warmup, image_size=(h, w), device=device)
        result.precision = precision

    table = Table(title=f"Benchmark Results: {model}", show_header=False, border_style="blue")
    table.add_column("Metric", style="bold cyan", width=24)
    table.add_column("Value", justify="right")

    table.add_row("Model", result.model_name)
    table.add_row("Device", result.device)
    table.add_row("Precision", result.precision)
    table.add_row("Iterations", str(result.num_iters))
    table.add_section()
    table.add_row("Mean Latency", f"{result.mean_ms:.2f} ms")
    table.add_row("Median Latency", f"{result.median_ms:.2f} ms")
    table.add_row("P95 Latency", f"{result.p95_ms:.2f} ms")
    table.add_row("P99 Latency", f"{result.p99_ms:.2f} ms")
    table.add_row("Min Latency", f"{result.min_ms:.2f} ms")
    table.add_row("Max Latency", f"{result.max_ms:.2f} ms")
    table.add_section()
    table.add_row("Throughput", f"{result.throughput:.1f} actions/sec")
    table.add_row("Effective Control Hz", f"{result.throughput:.1f} Hz")
    table.add_row("GPU Peak Memory", f"{result.gpu_memory_mb:.0f} MB")

    if result.vision_encoder_ms > 0:
        table.add_section()
        table.add_row("Vision Encoder", f"{result.vision_encoder_ms:.2f} ms")
        table.add_row("Language Model", f"{result.language_model_ms:.2f} ms")
        table.add_row("Action Head", f"{result.action_head_ms:.2f} ms")

    console.print()
    console.print(table)

    if baseline:
        try:
            with open(baseline) as f:
                baseline_data = json.load(f)
            base_mean = baseline_data["mean_ms"]
            speedup = base_mean / result.mean_ms if result.mean_ms > 0 else 0
            color = "green" if speedup >= 1.0 else "red"
            console.print(f"\n[{color}]Speedup vs baseline: {speedup:.2f}x[/{color}]")
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
            console.print(f"\n[yellow]Could not load baseline: {e}[/yellow]")

    if output:
        import dataclasses
        with open(output, "w") as f:
            json.dump(dataclasses.asdict(result), f, indent=2)
        console.print(f"\n[dim]Results saved to {output}[/dim]")

    console.print()


@cli.command()
@click.option("--model", required=True, help="Model name or path")
@click.option("--format", "fmt", required=True, type=click.Choice(["tensorrt", "onnx"]),
              help="Export format")
@click.option("--precision", default="fp16", type=click.Choice(["fp32", "fp16", "int8", "int4"]))
@click.option("--output", required=True, help="Output directory for exported model")
@click.option("--max-batch-size", default=1, help="Maximum batch size for exported model")
def export(model, fmt, precision, output, max_batch_size):
    """Export a VLA model to an optimized format."""
    from rich.console import Console
    console = Console()

    console.print(f"\n[bold]Exporting model:[/bold] {model}")
    console.print(f"[bold]Format:[/bold] {fmt}  [bold]Precision:[/bold] {precision}")
    console.print(f"[bold]Output:[/bold] {output}\n")

    with console.status("Loading model..."):
        from vlaserve import load_model
        m = load_model(model, device="cuda", dtype=_precision_to_dtype(precision))

    import os
    os.makedirs(output, exist_ok=True)

    with console.status(f"Exporting to {fmt}..."):
        if fmt == "tensorrt":
            from vlaserve.export import export_to_tensorrt
            result = export_to_tensorrt(
                m, output_path=output, precision=precision, max_batch_size=max_batch_size,
            )
        else:
            from vlaserve.export import export_to_onnx
            result = export_to_onnx(m, output_dir=output)

    output_path = getattr(result, "engine_path", getattr(result, "onnx_path", output))
    console.print(f"[green]Export complete:[/green] {output_path}\n")


@cli.command()
@click.option("--model", required=True, help="Model name or path")
@click.option("--host", default="0.0.0.0", help="Server host address")
@click.option("--port", default=50051, help="Server port (gRPC)")
@click.option("--http-port", default=8080, help="HTTP/REST port")
@click.option("--precision", default="fp16", type=click.Choice(["fp32", "fp16", "bf16", "int8", "int4"]))
@click.option("--max-batch-size", default=1, help="Maximum batch size")
@click.option("--workers", default=1, help="Number of worker processes")
def serve(model, host, port, http_port, precision, max_batch_size, workers):
    """Start a gRPC + HTTP serving endpoint for a VLA model."""
    from rich.console import Console
    console = Console()

    console.print(f"\n[bold]Starting vla-serve[/bold]")
    console.print(f"  Model:     {model}")
    console.print(f"  Precision: {precision}")
    console.print(f"  gRPC:      {host}:{port}")
    console.print(f"  HTTP:      {host}:{http_port}")
    console.print(f"  Workers:   {workers}\n")

    with console.status("Loading model..."):
        from vlaserve import load_model
        m = load_model(model, device="cuda", dtype=_precision_to_dtype(precision))

    from vlaserve.serving import VLAServer
    server = VLAServer(
        model=m,
        host=host,
        port=port,
        max_batch_size=max_batch_size,
    )
    server.start()
    console.print("[green]Server started. Press Ctrl+C to stop.[/green]\n")
    try:
        server._stop_event.wait()
    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down...[/yellow]")
        server.stop()


@cli.command("list-models")
def list_models():
    """List supported VLA models and their properties."""
    from rich.console import Console
    from rich.table import Table

    console = Console()

    models = [
        ("openvla/openvla-7b", "7B", "OpenVLA", "224x224", "7-DoF"),
        ("openvla/openvla-7b-finetuned", "7B", "OpenVLA (finetuned)", "224x224", "7-DoF"),
        ("physical-intelligence/pi0", "3B", "Pi0", "256x256", "7-DoF"),
        ("physical-intelligence/pi0-fast", "3B", "Pi0-FAST", "256x256", "7-DoF"),
        ("lerobot/act-so100", "80M", "ACT", "480x640", "6-DoF"),
        ("lerobot/diffusion-so100", "110M", "Diffusion Policy", "96x96", "6-DoF"),
    ]

    table = Table(title="Supported VLA Models")
    table.add_column("Model", style="cyan")
    table.add_column("Size", justify="right")
    table.add_column("Architecture")
    table.add_column("Image Size")
    table.add_column("Action Space")

    for m in models:
        table.add_row(*m)

    console.print()
    console.print(table)
    console.print()


@cli.command()
@click.option("--model", required=True, help="Model name or path")
def info(model):
    """Show detailed information about a VLA model."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = Console()

    from vlaserve.benchmark.hardware import detect_hardware, recommend_precision
    hw = detect_hardware()

    table = Table(show_header=False, border_style="blue")
    table.add_column("Key", style="bold cyan", width=24)
    table.add_column("Value")

    table.add_row("Model", model)
    table.add_row("", "")

    table.add_row("[bold]Hardware[/bold]", "")
    table.add_row("GPU", hw.gpu_model)
    table.add_row("GPU Memory", f"{hw.gpu_memory_mb} MB")
    table.add_row("Compute Capability", hw.compute_capability)
    table.add_row("CUDA Version", hw.cuda_version)
    table.add_row("TensorRT Version", hw.tensorrt_version)
    table.add_row("CPU", hw.cpu_model)
    table.add_row("RAM", f"{hw.ram_gb} GB")

    if hw.is_jetson:
        table.add_row("Jetson Model", hw.jetson_model)

    table.add_row("", "")
    table.add_row("[bold]Recommendation[/bold]", "")
    table.add_row("Precision", recommend_precision(hw))

    console.print()
    console.print(table)
    console.print()


@cli.command()
@click.option("--model", required=True, help="Model name or path")
@click.option("--device", default="cuda", help="Device to run on")
@click.option("--precision", default="fp16", type=click.Choice(["fp32", "fp16", "bf16", "int8", "int4"]))
@click.option("--num-iters", default=50, help="Number of profiling iterations")
def profile(model, device, precision, num_iters):
    """Run detailed profiling with per-component latency breakdown."""
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel

    console = Console()

    console.print(f"\n[bold]Profiling:[/bold] {model}")
    console.print(f"[bold]Device:[/bold] {device}  [bold]Precision:[/bold] {precision}\n")

    with console.status("Loading model..."):
        from vlaserve import load_model
        m = load_model(model, device=device, dtype=_precision_to_dtype(precision))

    with console.status(f"Profiling ({num_iters} iters)..."):
        from vlaserve.benchmark.runner import benchmark_model
        result = benchmark_model(m, num_iters=num_iters, warmup=10, device=device)
        result.precision = precision

    table = Table(title="Profile Breakdown", border_style="green")
    table.add_column("Component", style="cyan")
    table.add_column("Mean (ms)", justify="right")
    table.add_column("% of Total", justify="right")
    table.add_column("Bar")

    total = result.mean_ms or 1.0
    components = [
        ("Vision Encoder", result.vision_encoder_ms),
        ("Language Model", result.language_model_ms),
        ("Action Head", result.action_head_ms),
    ]

    if all(v == 0 for _, v in components):
        components = [("End-to-End", result.mean_ms)]

    for name, ms in components:
        pct = (ms / total) * 100
        bar_len = int(pct / 2)
        bar = "█" * bar_len + "░" * (50 - bar_len)
        table.add_row(name, f"{ms:.2f}", f"{pct:.1f}%", bar)

    console.print(table)

    summary = Table(title="Summary", show_header=False, border_style="blue")
    summary.add_column("Metric", style="bold cyan", width=24)
    summary.add_column("Value", justify="right")
    summary.add_row("Total Mean Latency", f"{result.mean_ms:.2f} ms")
    summary.add_row("Throughput", f"{result.throughput:.1f} actions/sec")
    summary.add_row("Effective Control Hz", f"{result.throughput:.1f} Hz")
    summary.add_row("GPU Peak Memory", f"{result.gpu_memory_mb:.0f} MB")

    console.print()
    console.print(summary)
    console.print()


def _precision_to_dtype(precision: str):
    import torch
    mapping = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    return mapping.get(precision, torch.float16)


def main():
    cli()


if __name__ == "__main__":
    main()
