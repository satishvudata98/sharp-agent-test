"""CLI entrypoint for the ingestion pipeline.

Usage examples:
    sharp-ingest --path ./data/sample_docs --product-family AC
    sharp-ingest --path manual.pdf --product-family Refrigerator --model SJ-VX55E
    python -m app.ingestion.cli --path ./data --product-family AC --document-type manual
"""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sharp-ingest",
        description="Ingest Sharp product documents into the Chroma vector store.",
    )
    p.add_argument("--path", required=True, help="File or directory to ingest")
    p.add_argument("--product-family", required=True, help="Product line (e.g. AC, Refrigerator)")
    p.add_argument("--model", default=None, help="Specific model number (optional)")
    p.add_argument("--document-type", default="manual", help="Document type (default: manual)")
    p.add_argument("--glob", default="**/*.pdf", help="Glob pattern for directory mode (default: **/*.pdf)")
    p.add_argument("--landingai", action="store_true", help="Force LandingAI ADE for all files")
    return p


def main(argv: list[str] | None = None) -> int:
    from pathlib import Path
    from app.ingestion.pipeline import ingest_file, ingest_directory

    parser = build_parser()
    args = parser.parse_args(argv)
    path = Path(args.path)

    if path.is_dir():
        results = ingest_directory(
            path,
            product_family=args.product_family,
            model_number=args.model,
            document_type=args.document_type,
            glob=args.glob,
        )
        total = sum(v for v in results.values() if v >= 0)
        failed = [k for k, v in results.items() if v < 0]
        print(f"\nIngestion complete: {len(results)} files, {total} total chunks.")
        if failed:
            print(f"Failed files: {failed}", file=sys.stderr)
            return 1
    else:
        count = ingest_file(
            path,
            product_family=args.product_family,
            model_number=args.model,
            document_type=args.document_type,
            force_landingai=args.landingai,
        )
        print(f"Ingested {path.name}: {count} chunks.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
