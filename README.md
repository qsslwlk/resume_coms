# Text-first discursive observatory POC

This repository contains a first POC for a sober, aggregate and traceable observatory of public discursive reception from YouTube comments.

## What it does

Collects public YouTube comments from a manually curated video registry, anonymizes them, annotates them with either an LLM or a deterministic mock annotator, summarizes reception by video and by day, and generates a weekly discursive report.

## What it does not do

It does not measure public opinion, predict votes, score individuals, infer sensitive attributes, or perform microtargeting. It does not generate personalized persuasion recommendations.

## Quickstart

The local machine currently exposes `python3`; replace it with `python` if your environment aliases Python 3 that way.

```bash
python3 scripts/run_text_poc_pipeline.py \
  --video-registry config/video_registry.yml \
  --taxonomy config/discourse_taxonomy.example.json \
  --output-dir outputs \
  --mock \
  --max-comments-per-video 20
```

## Running with YouTube and OpenAI

```bash
export YOUTUBE_API_KEY="..."
export OPENAI_API_KEY="..."

python3 scripts/run_text_poc_pipeline.py \
  --video-registry config/video_registry.yml \
  --taxonomy config/discourse_taxonomy.example.json \
  --output-dir outputs \
  --llm-provider openai \
  --model gpt-4.1-mini \
  --max-comments-per-video 100
```

## Running V2 with Ollama

Start Ollama locally, pull a model, then run the pipeline with the V2 structured-summary schema.

```bash
ollama pull llama3.1
ollama serve
```

```bash
python3 scripts/run_text_poc_pipeline.py \
  --video-registry config/video_registry.yml \
  --taxonomy config/discourse_taxonomy.example.json \
  --output-dir outputs \
  --llm-provider ollama \
  --model llama3.1 \
  --annotation-schema v2 \
  --max-comments-per-video 100
```

The V2 annotation prompt asks the local model to return this JSON shape per comment:

```json
{
  "comment_id": "...",
  "video_id": "...",
  "date": "...",
  "source_actor": "RN/LFI/Media",
  "clean_text": "...",
  "reformulated_comment": "...",
  "summary": "...",
  "main_claim": "...",
  "target": "...",
  "stance": "supportive/hostile/ambivalent/unclear",
  "tone": "...",
  "frame": "...",
  "evidence_quote": "..."
}
```

If Ollama runs on another host, set `OLLAMA_HOST`, for example:

```bash
export OLLAMA_HOST="http://localhost:11434"
```

## Individual commands

```bash
python3 scripts/collect_youtube_comments.py \
  --video-registry config/video_registry.yml \
  --output-dir outputs/raw \
  --max-comments-per-video 100 \
  --mock

python3 scripts/annotate_comments_text_first.py \
  --input outputs/raw/{run_id}/youtube_comments_raw_anonymized.csv \
  --taxonomy config/discourse_taxonomy.example.json \
  --output-dir outputs/processed/{run_id} \
  --llm-provider ollama \
  --model llama3.1 \
  --annotation-schema v2

python3 scripts/summarize_by_video.py \
  --annotations outputs/processed/{run_id}/comment_annotations.jsonl \
  --video-metadata outputs/raw/{run_id}/video_metadata.csv \
  --output-dir outputs/summaries/{run_id}

python3 scripts/summarize_by_day.py \
  --annotations outputs/processed/{run_id}/comment_annotations.jsonl \
  --output-dir outputs/summaries/{run_id}

python3 scripts/summarize_run.py \
  --annotations outputs/processed/{run_id}/comment_annotations.jsonl \
  --video-summaries outputs/summaries/{run_id}/video_summaries.jsonl \
  --daily-summaries outputs/summaries/{run_id}/daily_summaries.jsonl \
  --output-dir outputs/reports/{run_id}
```

## Outputs

- `outputs/raw/{run_id}/youtube_comments_raw.csv`
- `outputs/raw/{run_id}/youtube_comments_raw_anonymized.csv`
- `outputs/processed/{run_id}/comment_annotations.jsonl`
- `outputs/processed/{run_id}/comment_annotations.csv`
- `outputs/processed/{run_id}/quality_report.json`
- `outputs/summaries/{run_id}/video_summaries.jsonl`
- `outputs/summaries/{run_id}/daily_summaries.jsonl`
- `outputs/reports/{run_id}/run_summary.json`
- `outputs/reports/{run_id}/weekly_discursive_report.md`
- `outputs/dashboard/{run_id}/dashboard_manifest.json`

Dashboard tables are written as Parquet when `pyarrow` or `fastparquet` is installed. If neither engine is available, the pipeline writes CSV equivalents and records the fallback in `dashboard_manifest.json`.

## Methodological limits

- YouTube comments are not representative of the electorate.
- The system analyzes public reception traces, not general public opinion.
- The system must not be used for individual scoring.
- The system must not infer sensitive attributes.
- The system must not produce personalized persuasion recommendations.
- Results must be validated by human reading.
- Syntheses are interpretation aids, not causal proof.

## Tests

```bash
python3 -m unittest discover -s tests
```
