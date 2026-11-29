"""Offline preview by default. --send explicitly transmits summary-only telemetry.

For --send, set LANGSMITH_API_KEY in your local environment. Never commit it.
"""

import argparse
import json
import os
from tempfile import TemporaryDirectory

from _sample import build_sample

from langchain_raglineage import RAGLineageRetriever, TraceOptions
from langchain_raglineage.tracing import trace_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args()
    client = None
    if args.send:
        if not os.environ.get("LANGSMITH_API_KEY"):
            parser.error("--send requires LANGSMITH_API_KEY")
        from langsmith import Client

        client = Client()
    try:
        with TemporaryDirectory() as directory:
            engine = build_sample(directory)
            options = TraceOptions(enabled=args.send, client=client)
            documents = RAGLineageRetriever(engine=engine, top_k=1, tracing=options).invoke(
                "refund"
            )
            print(json.dumps(trace_payload(documents, "v1", options), indent=2))
        if client:
            client.flush()
    finally:
        if client:
            client.close()


if __name__ == "__main__":
    main()
