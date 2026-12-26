# Resultados da primeira corrida

Intervalo de dados: 2025-12-26 a 2026-12-25, BTC/USDT spot, barras de 30 segundos.
Walk-forward com 60 dias mínimos de treino, teste de 30 dias e embargo de 3 barras.
Custos: comissão taker de 10 bp, slippage de 1 bp e meio spread estimado pelo Roll.

## Backtest fora da amostra

- Barras de teste: 878 400
- Operações fechadas: 0
- PnL: 0
- Tempo em mercado: 0

Motivos:

- `invalid_input`: 674 305 barras, sobretudo porque o Roll ficou inválido quando a covariância das variações de preço não era negativa.
- `no_edge`: 204 082 barras em que o Expected Value, já com custos, ficou negativo. O maior EV observado foi cerca de -0,00018.
- `insufficient_outcomes`: 13 barras no início da estimativa de ganhos e perdas.

O retorno absoluto mediano do horizonte ficou perto de 2,5 bp, abaixo do custo de ida e volta da comissão taker. Com estes dados e estes custos, o sistema não deve operar.

Isto não é uma prova de que nenhuma regra em BTC tenha vantagem. É o resultado deste motor, neste horizonte, com este modelo e estes custos.

## Ataques

Os seis ataques foram bloqueados pela porta de qualidade ou pela validação do livro: barras apagadas, negócios duplicados, outliers, repetição de um bloco antigo, salto no livro e spread cruzado.

## Paper trading

Uma sessão ao vivo carregou o Modelo A, leu o livro sincronizado e produziu probabilidade a cada 30 segundos. As decisões foram `hold` com motivo `no_edge`. Duas previsões já tinham retorno realizado no fim da sessão curta; essa amostra é pequena demais para medir acerto.

## Modelo B

Com 3 054 linhas alinhadas de livro e velas, o Modelo B treinou e ficou calibrado. Abaixo de 3 000 snapshots, o comando recusa o treino. O Modelo B ainda não foi submetido a um paper trading longo nem a um período de teste posterior.
