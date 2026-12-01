"""Prepare the four benchmark inputs using installed split resources."""

import json
from importlib import import_module

from ..config.resolve import resource_path


def prepare(args):
    options = {
        "output_root": args.output_root,
        "split_manifest_root": args.split_manifest_root
        or resource_path(f"splits/{args.benchmark}"),
    }
    if args.benchmark == "spreadsheetbench":
        if args.source_archive is None:
            raise ValueError("SpreadsheetBench needs --source-archive")
        options["source_archive"] = args.source_archive
    elif args.benchmark != "webshop":
        if args.source_root is None:
            raise ValueError(f"{args.benchmark} needs --source-root")
        options["source_root"] = args.source_root
    module = import_module(f"splice.benchmarks.{args.benchmark}.materialize")
    print(json.dumps(module.materialize(**options), indent=2))
    return 0
