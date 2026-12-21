"""Parallel Task API Deep Research starter CLI."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from parallel import APIStatusError, APITimeoutError, Parallel
from parallel.types import TaskSpecParam, TextSchemaParam

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def _call_with_retry(fn: Any, *, max_attempts: int = 5) -> Any:
    """Retry only 408, 429, 5xx, and client timeouts with exponential backoff."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except APITimeoutError:
            if attempt == max_attempts - 1:
                raise
        except APIStatusError as exc:
            if exc.status_code not in RETRYABLE_STATUS_CODES or attempt == max_attempts - 1:
                raise
        delay = min(2**attempt, 30) + random.uniform(0, 1)
        time.sleep(delay)


def _extract_citations(basis: Any) -> list[dict[str, str]]:
    """Collect unique citation URLs and titles from TaskRun output basis."""
    seen: set[str] = set()
    citations: list[dict[str, str]] = []
    for entry in basis or []:
        for cite in getattr(entry, "citations", None) or []:
            url = getattr(cite, "url", None)
            if url and url not in seen:
                seen.add(url)
                citations.append(
                    {
                        "title": getattr(cite, "title", None) or "",
                        "url": url,
                    }
                )
    return citations


def _to_jsonable(value: Any) -> Any:
    """Convert Pydantic models and nested containers to JSON-serializable values."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    return value


def fetch_existing_run(run_id: str) -> tuple[Any, Any]:
    """Fetch an already-completed Parallel task run and its result without creating a new run."""
    load_dotenv()
    if not os.environ.get("PARALLEL_API_KEY"):
        raise RuntimeError(
            "PARALLEL_API_KEY is not set. Add PARALLEL_API_KEY=<your key> to .env."
        )
    client = Parallel()
    run = _call_with_retry(lambda: client.task_run.retrieve(run_id))
    result = _call_with_retry(
        lambda: client.task_run.result(run_id, api_timeout=60)
    )
    return run, result


def run_deep_research(
    query: str,
    *,
    processor: str = "ultra",
    output_format: str = "text",
    guidance: str | None = None,
    previous_interaction_id: str | None = None,
    poll_interval: int = 15,
    max_wait_seconds: int = 3600,
) -> tuple[Any, Any]:
    """Create a Parallel Deep Research task run, poll until done, and return (run, result)."""
    load_dotenv()
    if not os.environ.get("PARALLEL_API_KEY"):
        raise RuntimeError(
            "PARALLEL_API_KEY is not set. Add PARALLEL_API_KEY=<your key> to .env."
        )

    if len(query) > 15_000:
        print(
            "Warning: input exceeds 15,000 characters; Deep Research works best with concise prompts.",
            file=sys.stderr,
        )

    client = Parallel()  # Reads PARALLEL_API_KEY from the environment

    create_kwargs: dict[str, Any] = {
        "input": query,
        "processor": processor,
    }
    if previous_interaction_id:
        create_kwargs["previous_interaction_id"] = previous_interaction_id

    if output_format == "text":
        text_schema: TextSchemaParam = {"type": "text"}
        if guidance:
            text_schema["description"] = guidance
        create_kwargs["task_spec"] = TaskSpecParam(output_schema=text_schema)
    elif output_format != "auto":
        raise ValueError(f"Unsupported format: {output_format}")

    task_run = _call_with_retry(lambda: client.task_run.create(**create_kwargs))
    print(
        f"Created run_id={task_run.run_id} interaction_id={task_run.interaction_id} "
        f"processor={task_run.processor} status={task_run.status}",
        file=sys.stderr,
    )

    deadline = time.monotonic() + max_wait_seconds
    status_run = task_run
    while True:
        if status_run.status == "completed":
            break
        if status_run.status in {"failed", "cancelled", "canceled"}:
            raise RuntimeError(
                f"Task run {task_run.run_id} ended with status={status_run.status}: {status_run.error}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Task run {task_run.run_id} did not complete within {max_wait_seconds}s "
                f"(last status: {status_run.status})."
            )
        time.sleep(poll_interval)
        status_run = _call_with_retry(lambda: client.task_run.retrieve(task_run.run_id))
        print(f"Status: {status_run.status}", file=sys.stderr)

    if status_run.warnings:
        print(f"Warnings: {status_run.warnings}", file=sys.stderr)

    run_result = _call_with_retry(
        lambda: client.task_run.result(task_run.run_id, api_timeout=60)
    )
    return status_run, run_result


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run a Parallel Task API Deep Research query."
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Natural-language research question or prompt",
    )
    parser.add_argument(
        "--query-file",
        type=Path,
        default=None,
        help="Path to a UTF-8 text/markdown file containing the research prompt",
    )
    parser.add_argument(
        "--fetch-run-id",
        default=None,
        help="Fetch an existing completed run_id instead of starting a new paid run",
    )
    parser.add_argument(
        "--processor",
        default=None,
        help="Task processor (default: ultra, or core for --previous-interaction-id follow-ups)",
    )
    parser.add_argument(
        "--format",
        choices=["text", "auto"],
        default="text",
        help="Output format: 'text' (markdown report) or 'auto' (structured JSON)",
    )
    parser.add_argument(
        "--guidance",
        default=None,
        help="Optional description steering the report when --format text is used",
    )
    parser.add_argument(
        "--previous-interaction-id",
        default=None,
        help="Follow up on an earlier research run using its interaction_id",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=15,
        help="Seconds between status checks (default: 15)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Max seconds to wait for completion (default: 3600)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional file path to save the output report or JSON",
    )
    parser.add_argument(
        "--metadata-out",
        type=Path,
        default=None,
        help="Optional JSON file path to save run metadata and full basis citations",
    )
    args = parser.parse_args()

    try:
        if args.fetch_run_id:
            run, result = fetch_existing_run(args.fetch_run_id)
        else:
            if args.query_file:
                query = args.query_file.read_text(encoding="utf-8").strip()
            elif args.query:
                query = args.query
            else:
                parser.error("Provide a query, --query-file, or --fetch-run-id.")

            processor = args.processor or (
                "core" if args.previous_interaction_id else "ultra"
            )
            run, result = run_deep_research(
                query,
                processor=processor,
                output_format=args.format,
                guidance=args.guidance,
                previous_interaction_id=args.previous_interaction_id,
                poll_interval=args.poll_interval,
                max_wait_seconds=args.timeout,
            )
    except APIStatusError as exc:
        print(f"Parallel API error ({exc.status_code}): {exc.message}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output = result.output
    if isinstance(output.content, str):
        rendered = output.content
    else:
        rendered = json.dumps(output.content, indent=2, ensure_ascii=False)

    citations = _extract_citations(output.basis)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(f"Saved output to {args.out}", file=sys.stderr)

    if args.metadata_out:
        args.metadata_out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "run_id": run.run_id,
            "interaction_id": run.interaction_id,
            "processor": run.processor,
            "status": run.status,
            "warnings": _to_jsonable(run.warnings),
            "citation_count": len(citations),
            "citations": citations,
            "basis": _to_jsonable(output.basis or []),
        }
        args.metadata_out.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Saved metadata to {args.metadata_out}", file=sys.stderr)

    print(rendered)

    print(
        f"\nCompleted run_id={run.run_id} interaction_id={run.interaction_id} "
        f"citations={len(citations)}",
        file=sys.stderr,
    )
    for cite in citations[:5]:
        print(f"  - {cite['title'] or cite['url']} ({cite['url']})", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
