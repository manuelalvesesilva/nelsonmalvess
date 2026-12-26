# BTC Quant Engine

Motor de decisão quantitativa para BTC/USDT spot. A cada 30 segundos decide comprar, vender ou não operar. Não envia ordens reais.

A arquitectura está em [docs/architecture.md](docs/architecture.md).

## Instalação

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install -e .
```

## Uso

```bash
btc-quant download --days 365
btc-quant backtest
btc-quant adversarial
btc-quant collect-book --seconds 120
btc-quant paper --seconds 90
btc-quant train-model-b
```

O backtest de um ano usa velas de 1 segundo e `aggTrades` públicos. O Queue Imbalance só entra depois da recolha do livro. O Modelo B recusa treinar enquanto a amostra de livro for curta.

A primeira corrida, com custos taker, não operou fora da amostra. O relatório está em [docs/results.md](docs/results.md).

Os dados ficam em `data/` e os relatórios em `artifacts/`. Estas pastas não são versionadas.
