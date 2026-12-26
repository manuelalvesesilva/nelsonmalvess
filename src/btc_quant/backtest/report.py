from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def write_backtest_report(result: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = result["summary"]
    (out_dir / "backtest_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    result["equity"].to_parquet(out_dir / "equity.parquet", index=False)
    if isinstance(result["trades"], pd.DataFrame) and not result["trades"].empty:
        result["trades"].to_parquet(out_dir / "trades.parquet", index=False)

    lines = [
        "# Relatório de backtest BTC/USDT",
        "",
        "Métricas do período de teste, líquidas de custos. O período de treino não entra neste resultado.",
        "",
        f"- PnL: {summary['pnl']:.4f}",
        f"- Equity final: {summary['end_equity']:.4f}",
        f"- Drawdown máximo: {summary['max_drawdown']}",
        f"- Taxa de acerto: {summary['hit_rate']}",
        f"- Profit factor: {summary['profit_factor']}",
        f"- Operações fechadas: {summary['trades']}",
        f"- Tempo em mercado: {summary['time_in_market']:.4f}",
        f"- Expected Shortfall 95%: {summary['expected_shortfall_95']}",
        "",
        "## Regimes",
        "",
    ]
    for name, payload in summary.get("regime", {}).items():
        lines.append(f"- {name}: barras={payload['bars']} pnl={payload['pnl']:.4f} holds={payload['holds']}")
    pnl = summary["pnl"]
    if "reason" in result["equity"].columns:
        lines.extend(["", "## Motivos de decisão", ""])
        for reason, count in result["equity"]["reason"].value_counts().items():
            lines.append(f"- {reason}: {int(count)}")
    lines.extend(["", "## Conclusão", ""])
    if pnl is None or pnl <= 0:
        lines.append("O EV líquido fora da amostra não é positivo. O sistema não deve operar com estes resultados.")
    else:
        lines.append(
            "O PnL fora da amostra é positivo neste intervalo. Isto não prova vantagem sustentável; falta paper trading e uma amostra posterior."
        )
    path = out_dir / "backtest_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
