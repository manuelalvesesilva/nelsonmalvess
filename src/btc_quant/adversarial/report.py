from __future__ import annotations

import json
from pathlib import Path


def write_adversarial_report(reports: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adversarial_summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    lines = [
        "# Relatório adversarial",
        "",
        "Cada ataque indica o primeiro controlo que falha e se a porta de qualidade impede a operação.",
        "",
    ]
    passed = True
    for item in reports:
        status = "passou" if item.get("quality_blocked") else "falhou"
        if not item.get("quality_blocked"):
            passed = False
        lines.append(
            f"- {item['attack']}: {status}; primeiro ponto={item['first_failure']}; inválidos={item.get('invalid_share', 'n/a')}"
        )
    lines.extend(["", "## Conclusão", ""])
    if passed:
        lines.append("Todos os ataques foram bloqueados antes de uma ordem baseada em dados inválidos.")
    else:
        lines.append("Pelo menos um ataque não foi bloqueado. O motor não deve operar até essa falha ser corrigida.")
    path = out_dir / "adversarial_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
