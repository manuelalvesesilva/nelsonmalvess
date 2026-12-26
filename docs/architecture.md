# BTC Quant Engine — arquitectura

Sistema de decisão quantitativa para BTC/USDT spot. A cada 30 segundos decide comprar, vender ou não operar. O objectivo é medir, com custos, se existe vantagem estatística. Não operar é um resultado válido.

Não há ordens reais. Não há coeficientes copiados. Um ano de histórico não prova generalização.

## Dados

A Binance spot não publica velas de 30 segundos. O motor agrega velas de 1 segundo.

- Histórico: `data.binance.vision`, velas `1s` e `aggTrades` de BTCUSDT.
- Mercado ao vivo: REST `data-api.binance.vision` e WebSocket `data-stream.binance.vision`. São os endpoints públicos de dados de mercado usados quando `api.binance.com` e `stream.binance.com` recusam a localização.
- Os CSV spot não têm cabeçalho. Timestamps com 14 ou mais dígitos são microssegundos e passam a milissegundos.
- Barras de 30 segundos sem negócios, ou com velas de 1 segundo em falta, ficam marcadas como vazias ou incompletas. O motor não inventa preços.
- O livro de ordens é recolhido ao vivo. O backtest de um ano não usa Queue Imbalance histórico.

## Relógio

As features em `t` usam apenas dados com timestamp `<= t`. A execução simulada ocorre na barra seguinte, com custos de comissão, meio spread e slippage.

## Modelos

1. Parkinson — volatilidade numa janela de barras de 30 segundos.
2. Roll — spread implícito nas variações de preço. Inválido se a covariância não for negativa. No backtest histórico, um Roll inválido impede a decisão. Com livro ao vivo, o spread cotado é a referência e pode substituir o Roll em falta.
3. Theil-Sen — declive mediano do log-preço.
4. Z-Score — resíduo face à recta Theil-Sen, padronizado pela MAD. O sinal do declive e o sinal do resíduo distinguem continuação de deterioração.
5. Queue Imbalance — só com livro sincronizado, fresco e com spread não cruzado.
6. Regressão logística — Modelo A sem livro, para o backtest. Modelo B com Queue Imbalance, só depois de amostra própria suficiente. Probabilidades calibradas.
7. Expected Value — probabilidade vezes ganho e perda médios do passado, menos custos.
8. Fractional Kelly — fracção com tectos de posição, perda diária e exposição 1x.
9. Expected Shortfall — bloqueia posição nova se o ES exceder o orçamento.
10. Limiar adaptativo — sobe com volatilidade, má qualidade, pior acerto e regime extremo. Desce devagar e nunca abaixo do piso.

## Validação

Walk-forward com embargo igual ao horizonte mais o atraso de execução. As métricas aceites são as do período de teste, líquidas de custos, partidas por regime: alta, queda, lateral e volatilidade extrema.

## Ataques

O injector apaga barras, duplica negócios, insere preços extremos, repete um bloco antigo, salta updates do livro e cruza o spread. O relatório indica o primeiro modelo que fica inválido e se a porta de qualidade impede a operação.

## Processos

- `btc-quant download` e `btc-quant build-bars` preparam o histórico.
- `btc-quant backtest` corre o walk-forward do Modelo A.
- `btc-quant adversarial` corre os ataques.
- `btc-quant collect-book` grava snapshots do livro a cada segundo.
- `btc-quant paper` simula o ciclo de 30 segundos sem enviar ordens.
- `btc-quant train-model-b` treina o Modelo B apenas se a amostra de livro chegar ao mínimo.
