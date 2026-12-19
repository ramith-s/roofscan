"""Command line: ``roofscan <command> [estate]``."""

from __future__ import annotations

import argparse
import json
import sys

from . import pipeline
from .config import estate_paths, list_estates, load_estate, save_estate
from .model import NotEnoughLabels, describe


def _paths(args):
    if args.estate not in list_estates():
        sys.exit(f"Unknown estate '{args.estate}'. Known: {', '.join(list_estates()) or 'none'}")
    return estate_paths(args.estate)


def cmd_list(args):
    for eid in list_estates():
        e = load_estate(estate_paths(eid))
        tag = " (synthetic)" if e.synthetic else ""
        print(f"{eid:<20} {e.name}{tag}")


def cmd_sample(args):
    from .sample import SAMPLE_ID, generate

    p = estate_paths(SAMPLE_ID)
    generate(p, seed=args.seed)
    print(f"Wrote synthetic sample estate to {p.root}")


def cmd_fetch(args):
    from .fetch import fetch_estate

    p = _paths(args)
    meta = fetch_estate(load_estate(p), p, project=args.project)
    print(json.dumps(meta, indent=2))


def cmd_pvgis(args):
    from .pvgis import fetch_specific_yield

    p = _paths(args)
    estate = load_estate(p)
    lon, lat = estate.center
    out = fetch_specific_yield(lat, lon)
    estate.specific_yield_kwh_per_kwp = out["specific_yield_kwh_per_kwp"]
    estate.specific_yield_source = out["source"]
    save_estate(estate, p)
    print(json.dumps(out, indent=2))


def cmd_train(args):
    p = _paths(args)
    try:
        metrics = pipeline.evaluate_and_train(p, block_m=args.block_m)
    except NotEnoughLabels as exc:
        sys.exit(str(exc))
    print(describe(metrics))
    print(f"\nSaved model and metrics to {p.model_dir}")


def cmd_run(args):
    p = _paths(args)
    summary = pipeline.run(p)
    print(json.dumps(summary, indent=2))


def cmd_serve(args):
    import uvicorn

    uvicorn.run("roofscan.api:app", host=args.host, port=args.port, reload=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="roofscan", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list estates").set_defaults(fn=cmd_list)

    s = sub.add_parser("sample", help="generate the synthetic sample estate")
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=cmd_sample)

    f = sub.add_parser("fetch", help="download buildings + satellite features (Earth Engine)")
    f.add_argument("estate")
    f.add_argument("--project", required=True, help="Google Cloud project registered for EE")
    f.set_defaults(fn=cmd_fetch)

    v = sub.add_parser("pvgis", help="get yearly kWh per kWp for the estate from PVGIS")
    v.add_argument("estate")
    v.set_defaults(fn=cmd_pvgis)

    t = sub.add_parser("train", help="spatial cross-validation + train the roof classifier")
    t.add_argument("estate")
    t.add_argument("--block-m", type=float, default=pipeline.DEFAULT_BLOCK_M)
    t.set_defaults(fn=cmd_train)

    r = sub.add_parser("run", help="classify roofs, estimate solar, build sharing plan")
    r.add_argument("estate")
    r.set_defaults(fn=cmd_run)

    sv = sub.add_parser("serve", help="start the map app")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(fn=cmd_serve)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
