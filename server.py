"""Matryoshka Search: an embedding endpoint and a NeurIPS paper finder.

One process on one port (7860, behind the Runpod proxy):

    GET  /health     status, GPU and models
    POST /embed      embeddings at any Matryoshka size and precision
    GET  /search     search NeurIPS 2025 and 2026 papers
    GET  /docs       interactive API docs
    /                the Gradio demo
"""

from __future__ import annotations

import html
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Literal

import gradio as gr
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from common import (
    ROOT,
    format_document,
    format_query,
    gpu_name,
    load_config,
    load_model,
    load_papers,
    project_path,
)
from evaluate import encode
from mrl import (
    adaptive_rerank,
    bytes_per_vector,
    int8_ranges,
    quantize,
    similarity,
    truncate,
)

CONFIG = load_config()
DIMS = CONFIG["matryoshka"]["dims"]
FULL = DIMS[0]
PRECISIONS = CONFIG["evaluate"]["precisions"]
MODEL_LABELS = {
    "matryoshka": "Matryoshka fine-tune",
    "standard": "Standard fine-tune",
    "base": "EmbeddingGemma (no fine-tune)",
}
EXAMPLE_QUERIES = [
    "making LLM inference cheaper by compressing the KV cache",
    "diffusion models for protein design",
    "why does in-context learning work in transformers",
    "robots learning manipulation from human videos",
    "measuring hallucination in vision-language models",
    "federated learning with differential privacy",
]


class PaperIndex:
    """The demo's papers, embedded once by every available model."""

    def __init__(self, config: dict) -> None:
        """Load the papers and models and embed every paper.

        Args:
            config: Parsed config.yaml.
        """
        self.config = config
        self.lock = threading.Lock()
        self.started = time.time()
        self.latencies: list[float] = []
        self.queries_served = 0
        self.texts_embedded = 0

        # Papers from every demo year, newest first
        self.papers = [
            paper
            for year in config["data"]["demo_years"]
            for paper in load_papers(config, year)
        ]
        self.years = torch.tensor(
            [p["year"] for p in self.papers],
            device="cuda",
        )

        # Every model that exists yet; fine-tunes appear after training
        self.models = {}
        self.documents = {}
        for key, source in self.model_sources().items():
            self.models[key] = load_model(source, config, bf16=True)
            self.documents[key] = self.embed_papers(key, source)
            print(f"indexed {len(self.papers)} papers with {key}", flush=True)

    def model_sources(self) -> dict[str, str]:
        """Find the models to serve.

        Returns:
            Model key mapped to a Hugging Face id or a local folder.
        """
        sources = {}
        for key in ("matryoshka", "standard"):
            folder = project_path(self.config, "models") / f"{key}-s0"
            if (folder / "config.json").exists():
                sources[key] = str(folder)
        sources["base"] = self.config["model"]["id"]
        return sources

    def embed_papers(self, key: str, source: str) -> torch.Tensor:
        """Embed every paper with one model, cached on disk.

        Args:
            key: Model key, e.g. "matryoshka".
            source: Where the model came from, part of the cache key.

        Returns:
            Full-size unit-length embeddings, one row per paper.
        """
        stamp = f"{len(self.papers)}-{source}"
        folder = Path(source)
        if folder.exists():
            stamp += f"-{int(folder.stat().st_mtime)}"
        cache = project_path(self.config, "index") / f"{key}.pt"
        if cache.exists():
            saved = torch.load(cache)
            if saved["stamp"] == stamp:
                return saved["embeddings"].cuda()

        # 2025 papers have abstracts; 2026 papers only titles and topics
        texts = [
            format_document(
                self.config,
                p["abstract"] or p["topic"] or p["title"],
                title=p["title"],
            )
            for p in self.papers
        ]
        embeddings = encode(self.models[key], texts)
        torch.save({"stamp": stamp, "embeddings": embeddings.cpu()}, cache)
        return embeddings

    def embed(self, key: str, texts: list[str], kind: str) -> torch.Tensor:
        """Embed texts as queries or documents at full size.

        Args:
            key: Model key.
            texts: Raw texts; prompts are added here.
            kind: "query" or "document".

        Returns:
            Full-size unit-length embeddings.
        """
        if kind == "query":
            texts = [format_query(self.config, t) for t in texts]
        else:
            texts = [format_document(self.config, t) for t in texts]
        with self.lock:
            embeddings = encode(self.models[key], texts, batch_size=64)
        self.texts_embedded += len(texts)
        return embeddings

    def search(
        self,
        key: str,
        query: str,
        dim: int,
        precision: str,
        adaptive: bool,
        year: str,
        k: int = 10,
    ) -> dict:
        """Search the papers with one model at one size and precision.

        Args:
            key: Model key.
            query: Search text.
            dim: Matryoshka size to search at.
            precision: "float32", "int8" or "binary".
            adaptive: Shortlist at dim, then re-rank 100 at full size.
            year: "2025", "2026" or "both".
            k: Results to return.

        Returns:
            The results, their overlap with a full-size search, the
            latency and the index size this setting implies.
        """
        started = time.perf_counter()
        q_full = self.embed(key, [query], "query")

        # Restrict to the chosen year
        pool = torch.arange(len(self.papers), device="cuda")
        if year != "both":
            pool = pool[self.years == int(year)]
        d_full = self.documents[key][pool]

        # Search at the chosen size and precision
        q, d = truncate(q_full, dim), truncate(d_full, dim)
        ranges = int8_ranges(d) if precision == "int8" else None
        scores = similarity(q, d, precision, ranges)
        if adaptive:
            top, top_scores = adaptive_rerank(
                scores,
                q_full,
                d_full,
                self.config["evaluate"]["shortlist"],
            )
            top, top_scores = top[0, :k], top_scores[0, :k]
        else:
            top_scores, top = scores[0].topk(k)

        # Same query at full size, to show what shrinking changed
        reference = set((q_full @ d_full.T)[0].topk(k).indices.tolist())
        torch.cuda.synchronize()
        latency = (time.perf_counter() - started) * 1000

        self.queries_served += 1
        self.latencies = (self.latencies + [latency])[-500:]
        show_score = precision == "float32" or adaptive
        results = []
        for rank, (i, score) in enumerate(zip(top.tolist(), top_scores.tolist())):
            paper = self.papers[pool[i].item()]
            results.append({
                "rank": rank + 1,
                "title": paper["title"],
                "year": paper["year"],
                "topic": paper["topic"],
                "authors": paper["authors"][:3],
                "more_authors": max(len(paper["authors"]) - 3, 0),
                "url": paper["url"],
                "score": round(score, 4) if show_score else None,
                "in_full_size_top": i in reference,
            })
        size = bytes_per_vector(dim, precision)
        return {
            "model": key,
            "dim": dim,
            "precision": precision,
            "adaptive": adaptive,
            "results": results,
            "overlap_with_full_size": sum(r["in_full_size_top"] for r in results),
            "latency_ms": round(latency, 1),
            "bytes_per_paper": size,
            "gb_per_million_papers": round(size * 1e6 / 1e9, 4),
            "papers_searched": len(pool),
        }


INDEX = PaperIndex(CONFIG)


def load_summary() -> dict:
    """Read the benchmark summary written by plots.py, if it exists.

    Returns:
        Mean scores keyed by "model|method|precision|dim".
    """
    path = project_path(CONFIG, "results") / "summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def benchmark_score(model: str, method: str, precision: str, dim: int) -> str:
    """Held-out nDCG@10 for one setting, as display text.

    Args:
        model: Model key.
        method: "flat" or "adaptive".
        precision: "float32", "int8" or "binary".
        dim: Matryoshka size.

    Returns:
        "0.712 ± 0.004" style text, or "n/a".
    """
    row = load_summary().get(f"{model}|{method}|{precision}|{dim}")
    if not row:
        return "n/a"
    spread = f" ± {row['ndcg@10_std']:.3f}" if row.get("ndcg@10_std") else ""
    return f"{row['ndcg@10_mean']:.3f}{spread}"


# ---------------------------------------------------------------- API

api = FastAPI(
    title="Matryoshka Search API",
    description=(
        "EmbeddingGemma fine-tuned with the Matryoshka loss "
        "(Kusupati et al., NeurIPS 2022), served on Runpod."
    ),
    version="1.0",
)


class EmbedRequest(BaseModel):
    """Body of POST /embed."""

    texts: list[str] = Field(..., min_length=1, max_length=256)
    kind: Literal["query", "document"] = "document"
    dim: int = Field(768, ge=8, le=768)
    precision: Literal["float32", "int8", "binary"] = "float32"
    model: Literal["matryoshka", "standard", "base"] = "matryoshka"


def require_model(key: str) -> None:
    """Fail the request when a model is not loaded.

    Args:
        key: Model key.
    """
    if key not in INDEX.models:
        raise HTTPException(404, f"model '{key}' is not trained yet")


@api.get("/health")
def health() -> dict:
    """Report status, GPU, models and traffic.

    Returns:
        A small status record.
    """
    return {
        "status": "ok",
        "gpu": gpu_name(),
        "pod_id": os.environ.get("RUNPOD_POD_ID", CONFIG["runpod"]["pod_id"]),
        "models": list(INDEX.models),
        "papers": len(INDEX.papers),
        "queries_served": INDEX.queries_served,
    }


@api.post("/embed")
def embed(request: EmbedRequest) -> dict:
    """Embed texts at any Matryoshka size and precision.

    Args:
        request: Texts, kind, size, precision and model.

    Returns:
        The embeddings: floats for float32, integers in [-128, 127] for
        int8 (calibrated on the NeurIPS index), and packed bits as bytes
        (0-255) for binary, dim/8 per text.
    """
    require_model(request.model)
    if request.precision == "binary" and request.dim % 8:
        raise HTTPException(422, "binary needs a dim divisible by 8")

    started = time.perf_counter()
    full = INDEX.embed(request.model, request.texts, request.kind)
    vectors = truncate(full, request.dim)
    if request.precision == "float32":
        values = vectors.cpu().numpy().round(6).tolist()
    elif request.precision == "int8":
        corpus = truncate(INDEX.documents[request.model], request.dim)
        ranges = int8_ranges(corpus)
        values = quantize(vectors, "int8", ranges).int().cpu().tolist()
    else:
        bits = (vectors > 0).cpu().numpy()
        values = np.packbits(bits, axis=1).tolist()

    return {
        "model": request.model,
        "dim": request.dim,
        "precision": request.precision,
        "bytes_per_vector": bytes_per_vector(request.dim, request.precision),
        "embeddings": values,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }


@api.get("/search")
def search(
    q: str,
    dim: int = 128,
    precision: Literal["float32", "int8", "binary"] = "float32",
    adaptive: bool = False,
    model: Literal["matryoshka", "standard", "base"] = "matryoshka",
    year: Literal["2025", "2026", "both"] = "both",
    k: int = 10,
) -> dict:
    """Search NeurIPS 2025 and 2026 papers.

    Args:
        q: Search text.
        dim: Matryoshka size, 8 to 768.
        precision: "float32", "int8" or "binary".
        adaptive: Shortlist 100 at dim, then re-rank them at 768.
        model: "matryoshka", "standard" or "base".
        year: "2025", "2026" or "both".
        k: Number of results, 1 to 50.

    Returns:
        Ranked papers plus latency and index-size figures.
    """
    require_model(model)
    if not 8 <= dim <= FULL or not 1 <= k <= 50:
        raise HTTPException(422, "dim must be 8-768 and k 1-50")
    return INDEX.search(model, q, dim, precision, adaptive, year, k)


# ---------------------------------------------------------------- Demo

FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}
"""

CSS = """
.gradio-container { max-width: 1280px !important; margin: auto; }
.hero { padding: 18px 4px 6px; }
.hero .kicker { font-size: 13px; letter-spacing: .06em; text-transform: uppercase;
  color: #6366f1; font-weight: 600; }
.hero h1 { font-size: 34px; margin: 6px 0 4px; }
.hero p { font-size: 16px; color: #4b5563; max-width: 900px; margin: 0; }
.setting { background: #f8fafc; border: 1px solid #e5e7eb; border-radius: 12px;
  padding: 12px 16px; font-size: 15px; line-height: 1.6; }
.setting b { color: #111827; }
.col-head { display: flex; justify-content: space-between; align-items: baseline;
  border-bottom: 2px solid #e5e7eb; padding: 4px 2px 8px; margin-bottom: 6px; }
.col-head .name { font-weight: 700; font-size: 17px; }
.col-head.mrl .name { color: #4f46e5; }
.chip { display: inline-block; border-radius: 999px; padding: 2px 10px;
  font-size: 13px; font-weight: 600; }
.chip.good { background: #dcfce7; color: #166534; }
.chip.mid { background: #fef9c3; color: #854d0e; }
.chip.bad { background: #fee2e2; color: #991b1b; }
.res { padding: 8px 4px; border-bottom: 1px solid #f1f5f9; }
.res a { font-weight: 600; color: #111827; text-decoration: none; }
.res a:hover { color: #4f46e5; text-decoration: underline; }
.res .meta { font-size: 13px; color: #6b7280; margin-top: 2px; }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%;
  margin-right: 6px; }
.dot.kept { background: #22c55e; } .dot.new { background: #f59e0b; }
.legend { font-size: 13px; color: #6b7280; margin-top: 6px; }
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.stat { background: #f8fafc; border: 1px solid #e5e7eb; border-radius: 12px;
  padding: 12px 14px; }
.stat .v { font-size: 22px; font-weight: 700; color: #111827; }
.stat .l { font-size: 13px; color: #6b7280; }
table.ledger { width: 100%; border-collapse: collapse; font-size: 14px; }
table.ledger td, table.ledger th { padding: 6px 8px;
  border-bottom: 1px solid #e5e7eb; text-align: left; }
"""


def hero_html() -> str:
    """Title block of the demo.

    Returns:
        HTML for the header.
    """
    return f"""
<div class="hero">
  <div class="kicker">Paper → endpoint · Runpod × NeurIPS 2026</div>
  <h1>🪆 Matryoshka Search</h1>
  <p>Search {len(INDEX.papers):,} NeurIPS 2025 and 2026 papers with
  embeddings you can shrink from 768 numbers to 32. Two fine-tunes of
  EmbeddingGemma, same data and steps: one standard, one with the
  Matryoshka loss (Kusupati et al., NeurIPS 2022). Shrink the size and
  watch which one holds up.</p>
</div>"""


def setting_html(dim: int, precision: str, adaptive: bool) -> str:
    """Explain what the chosen setting costs and how well it scores.

    Args:
        dim: Matryoshka size.
        precision: "float32", "int8" or "binary".
        adaptive: Whether adaptive retrieval is on.

    Returns:
        HTML for the line above the results.
    """
    size = bytes_per_vector(dim, precision)
    full = bytes_per_vector(FULL, "float32")
    method = "adaptive" if adaptive else "flat"
    first = "first-pass " if adaptive else ""
    shrink = f"{full / size:,.0f}× smaller" if size < full else "full size"
    scores = " · ".join(
        f"{MODEL_LABELS[k]}: <b>{benchmark_score(k, method, precision, dim)}</b>"
        for k in ("standard", "matryoshka")
    )
    return f"""
<div class="setting">
  <b>{dim} numbers × {precision}</b>{' + re-rank top 100 at 768' if adaptive else ''}
  → <b>{size:g} bytes</b> per paper, <b>{size * 1e6 / 1e9:.3g} GB</b> {first}index
  per million papers ({shrink} than 768 × float32).<br>
  Held-out benchmark (NeurIPS 2025 title → abstract, nDCG@10, 3 seeds): {scores}
</div>"""


def column_html(result: dict, highlight: bool) -> str:
    """Render one model's search results.

    Args:
        result: Output of PaperIndex.search.
        highlight: Style the column as the Matryoshka model.

    Returns:
        HTML for the results column.
    """
    overlap = result["overlap_with_full_size"]
    level = "good" if overlap >= 8 else "mid" if overlap >= 5 else "bad"
    rows = []
    for r in result["results"]:
        dot = "kept" if r["in_full_size_top"] else "new"
        authors = ", ".join(r["authors"]) + (" et al." if r["more_authors"] else "")
        score = f" · {r['score']:.3f}" if r["score"] is not None else ""
        rows.append(f"""
<div class="res"><span class="dot {dot}"></span>{r['rank']}.
  <a href="{html.escape(r['url'])}" target="_blank">{html.escape(r['title'])}</a>
  <div class="meta">NeurIPS {r['year']} · {html.escape(r['topic'] or 'n/a')}
  · {html.escape(authors)}{score}</div></div>""")
    return f"""
<div class="col-head {'mrl' if highlight else ''}">
  <span class="name">{MODEL_LABELS[result['model']]}</span>
  <span class="chip {level}">{overlap}/10 same as full size</span>
</div>
{''.join(rows)}
<div class="legend"><span class="dot kept"></span>also in its own 768-number
top 10 <span class="dot new" style="margin-left:12px"></span>changed by
shrinking · {result['latency_ms']} ms</div>"""


def run_search(
    query: str,
    dim: int,
    precision: str,
    adaptive: bool,
    year: str,
    left_key: str,
) -> tuple[str, str, str]:
    """Search with two models side by side, for the demo.

    Args:
        query: Search text.
        dim: Matryoshka size.
        precision: "float32", "int8" or "binary".
        adaptive: Whether adaptive retrieval is on.
        year: "2025", "2026" or "both".
        left_key: Model to compare against the Matryoshka model.

    Returns:
        The setting line and the two results columns, as HTML.
    """
    if not query or not query.strip():
        return setting_html(dim, precision, adaptive), "", ""
    right_key = "matryoshka" if "matryoshka" in INDEX.models else "base"
    left_key = left_key if left_key in INDEX.models else "base"
    left = INDEX.search(left_key, query, dim, precision, adaptive, year)
    right = INDEX.search(right_key, query, dim, precision, adaptive, year)
    return (
        setting_html(dim, precision, adaptive),
        column_html(left, highlight=False),
        column_html(right, highlight=True),
    )


def gpu_stats() -> tuple[str, str]:
    """Read live GPU utilisation and memory from nvidia-smi.

    Returns:
        Utilisation and memory use as display text.
    """
    try:
        line = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip().splitlines()[0]
        util, used, total = [float(x) for x in line.split(",")]
        return f"{util:.0f}%", f"{used / 1024:.1f} / {total / 1024:.0f} GB"
    except Exception:
        return "n/a", "n/a"


def ledger_rows() -> list[dict]:
    """Read the GPU ledger written by the experiment scripts.

    Returns:
        One record per timed stage.
    """
    path = project_path(CONFIG, "results") / "ledger.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def runpod_html() -> str:
    """Live pod stats plus the GPU-hours ledger, for the Runpod tab.

    Returns:
        HTML for the tab.
    """
    util, memory = gpu_stats()
    latency = np.median(INDEX.latencies) if INDEX.latencies else 0
    serving_hours = (time.time() - INDEX.started) / 3600
    price = CONFIG["runpod"]["price_per_hr"]
    rows = ledger_rows()
    total_s = sum(r["seconds"] for r in rows)

    stats = [
        (gpu_name().replace("NVIDIA ", ""), f"Runpod {CONFIG['runpod']['cloud'].title()} Cloud · ${price}/hr"),
        (f"{INDEX.queries_served:,}", f"searches served · median {latency:.0f} ms"),
        (util, f"GPU utilisation · {memory}"),
        (f"{total_s / 3600:.3f} h", f"GPU time for all experiments · ${total_s / 3600 * price:.2f}"),
    ]
    cards = "".join(
        f'<div class="stat"><div class="v">{v}</div><div class="l">{l}</div></div>'
        for v, l in stats
    )
    table = "".join(
        f"<tr><td>{html.escape(r['stage'])}</td><td>{r['seconds']:.0f} s</td>"
        f"<td>{r['gpu_hours']:.4f}</td><td>${r['cost_usd']:.3f}</td></tr>"
        for r in rows
    )
    return f"""
<div class="stats">{cards}</div>
<p style="margin-top:14px">Serving for {serving_hours:.2f} h on pod
<code>{os.environ.get('RUNPOD_POD_ID', CONFIG['runpod']['pod_id'])}</code>
({CONFIG['runpod']['data_center']}). Every experiment stage is timed on
this GPU and priced at the pod's hourly rate:</p>
<table class="ledger"><tr><th>Stage</th><th>Time</th><th>GPU-hours</th>
<th>Cost</th></tr>{table}</table>"""


def api_markdown() -> str:
    """Usage examples for the endpoint, with this pod's public URL.

    Returns:
        Markdown for the API tab.
    """
    pod = os.environ.get("RUNPOD_POD_ID", CONFIG["runpod"]["pod_id"])
    url = f"https://{pod}-{CONFIG['runpod']['port']}.proxy.runpod.net"
    return f"""
### Endpoint: `{url}`

Interactive docs: [{url}/docs]({url}/docs)

**Search** NeurIPS papers at 64 numbers, re-ranking the top 100 at 768:
```bash
curl "{url}/search?q=kv+cache+compression&dim=64&adaptive=true&k=5"
```

**Embed** any text at any size and precision (`float32`, `int8`, `binary`):
```bash
curl -X POST {url}/embed -H "Content-Type: application/json" \\
  -d '{{"texts": ["Matryoshka embeddings"], "kind": "query", "dim": 128, "precision": "binary"}}'
```

Models: `matryoshka` (default), `standard`, `base`. Sizes: any `dim` from 8 to 768;
the Matryoshka model was trained at 768, 512, 256, 128, 64 and 32.
"""


def results_markdown() -> str:
    """The study's tables, written by plots.py.

    Returns:
        Markdown for the results tab.
    """
    path = project_path(CONFIG, "results") / "tables.md"
    if not path.exists():
        return "_Experiments still running: results appear here when done._"
    return path.read_text()


def build_demo() -> gr.Blocks:
    """Build the Gradio demo.

    Returns:
        The Blocks app, ready to mount.
    """
    plots = sorted((ROOT / CONFIG["paths"]["plots"]).glob("*.png"))
    compare = [
        (MODEL_LABELS[k], k)
        for k in ("standard", "base")
        if k in INDEX.models
    ]

    with gr.Blocks(
        theme=gr.themes.Soft(primary_hue="indigo"),
        css=CSS,
        js=FORCE_LIGHT,
        title="Matryoshka Search",
    ) as demo:
        gr.HTML(hero_html())

        with gr.Tabs():
            with gr.Tab("🔎 Paper finder"):
                with gr.Row():
                    query = gr.Textbox(
                        label="Search NeurIPS papers",
                        value=EXAMPLE_QUERIES[0],
                        scale=5,
                    )
                    go = gr.Button("Search", variant="primary", scale=1)
                gr.Examples(EXAMPLE_QUERIES, inputs=query, label="Try")

                with gr.Row():
                    dim = gr.Radio(
                        DIMS,
                        value=64,
                        label="Embedding size (numbers per paper)",
                        scale=3,
                    )
                    precision = gr.Radio(
                        PRECISIONS,
                        value="float32",
                        label="Precision",
                        scale=2,
                    )
                with gr.Row():
                    adaptive = gr.Checkbox(
                        label="Adaptive retrieval (paper §4.3): shortlist 100 "
                        "at this size, re-rank them at 768",
                        value=False,
                        scale=3,
                    )
                    year = gr.Radio(
                        [("2026 + 2025", "both"), ("2026", "2026"), ("2025", "2025")],
                        value="both",
                        label="Papers",
                        scale=2,
                    )
                    left_model = gr.Dropdown(
                        compare,
                        value=compare[0][1] if compare else "base",
                        label="Compare against",
                        scale=2,
                    )

                setting = gr.HTML()
                with gr.Row(equal_height=False):
                    left = gr.HTML()
                    right = gr.HTML()

            with gr.Tab("📊 Results"):
                gr.Markdown(results_markdown())
                for plot in plots:
                    gr.Image(
                        str(plot),
                        show_label=False,
                        show_download_button=True,
                        interactive=False,
                    )

            with gr.Tab("🔌 API"):
                gr.Markdown(api_markdown())

            with gr.Tab("⚡ Runpod"):
                pod = gr.HTML(runpod_html())
                gr.Timer(5).tick(runpod_html, outputs=pod, show_progress="hidden")

        # Every control re-runs the search, so dragging the size is live
        inputs = [query, dim, precision, adaptive, year, left_model]
        gr.on(
            triggers=[
                go.click,
                query.submit,
                dim.change,
                precision.change,
                adaptive.change,
                year.change,
                left_model.change,
                demo.load,
            ],
            fn=run_search,
            inputs=inputs,
            outputs=[setting, left, right],
            show_progress="hidden",
        )
    return demo


app = gr.mount_gradio_app(api, build_demo(), path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=CONFIG["runpod"]["port"])
