from __future__ import annotations

import argparse
import pickle
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from btc_quant.adversarial.inject import run_bar_attacks, run_book_attacks
from btc_quant.adversarial.report import write_adversarial_report
from btc_quant.backtest.engine import prepare_features, walk_forward
from btc_quant.backtest.report import write_backtest_report
from btc_quant.config import load_config
from btc_quant.data.collector import run_collector
from btc_quant.data.ingest import download_range, load_bars, load_klines_1s
from btc_quant.models.logistic import make_model_a
from btc_quant.paper.loop import paper_session
from btc_quant.paper.model_b import train_model_b


def _artifacts(config: dict) -> Path:
    path = Path(config["_root"]) / "artifacts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cmd_download(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    end = date.fromisoformat(args.end) if args.end else date.today() - timedelta(days=1)
    start = date.fromisoformat(args.start) if args.start else end - timedelta(days=args.days - 1)
    download_range(config, start, end, include_aggtrades=not args.klines_only)


def cmd_backtest(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    bars = load_bars(config)
    klines = load_klines_1s(config)
    features = prepare_features(bars, klines, config)
    result = walk_forward(features, config)
    report = write_backtest_report(result, _artifacts(config))
    model = make_model_a()
    embargo = int(config["execution_delay_bars"]) + int(config["horizon_bars"])
    model.fit(
        features.iloc[: max(0, len(features) - embargo)],
        float(config["walkforward"]["validation_fraction"]),
        int(config["risk"]["min_calibration_samples"]),
    )
    with (_artifacts(config) / "model_a.pkl").open("wb") as handle:
        pickle.dump(model, handle)
    features.to_parquet(_artifacts(config) / "features.parquet", index=False)
    print(report.read_text(encoding="utf-8"))


def cmd_adversarial(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    bars = load_bars(config)
    sample = bars.tail(min(len(bars), 4000)).reset_index(drop=True)
    reports = run_bar_attacks(sample, config, None)
    reports.extend(run_book_attacks(config))
    path = write_adversarial_report(reports, _artifacts(config))
    print(path.read_text(encoding="utf-8"))


def cmd_collect(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    path = run_collector(config, seconds=args.seconds)
    print(path)


def cmd_paper(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    path = paper_session(config, seconds=args.seconds)
    print(path)


def cmd_train_b(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    features_path = _artifacts(config) / "features.parquet"
    features = pd.read_parquet(features_path) if features_path.exists() else None
    result = train_model_b(config, features)
    model = result.pop("model", None)
    if model is not None:
        with (_artifacts(config) / "model_b.pkl").open("wb") as handle:
            pickle.dump(model, handle)
    print(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC Quant Engine")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser("download")
    download.add_argument("--start")
    download.add_argument("--end")
    download.add_argument("--days", type=int, default=365)
    download.add_argument("--klines-only", action="store_true")
    download.set_defaults(func=cmd_download)

    backtest = sub.add_parser("backtest")
    backtest.set_defaults(func=cmd_backtest)

    adversarial = sub.add_parser("adversarial")
    adversarial.set_defaults(func=cmd_adversarial)

    collect = sub.add_parser("collect-book")
    collect.add_argument("--seconds", type=float, default=None)
    collect.set_defaults(func=cmd_collect)

    paper = sub.add_parser("paper")
    paper.add_argument("--seconds", type=float, default=90)
    paper.set_defaults(func=cmd_paper)

    train_b = sub.add_parser("train-model-b")
    train_b.set_defaults(func=cmd_train_b)

    args = parser.parse_args()
    args.func(args)
