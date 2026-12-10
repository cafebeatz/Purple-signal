# Purple Signal — conector e execução ActivTrades MT5

O conector roda no Windows junto do MetaTrader 5. Envia saldo, equity, posições e candles M1 fechados ao Render; também recebe sinais aprovados e envia ordens para a conta Demo.

## Execução automática

- Conta permitida: login 6297698, servidor ActivTradesMarkets-Server, Demo e modo Netting.
- Volume fixo: 0,05 lote. Se o símbolo não aceitar exatamente esse volume, a ordem é bloqueada.
- Entrada a mercado após sinal M1 confirmado pela estratégia (confiança mínima 70) e estrutura Fibonacci A-B-C válida.
- Stop estrutural no pivô C; TP2 na extensão 161,8%.
- Ao tocar TP1 (127,2%), tenta fechar metade quantizada pelo passo do ativo. Exemplo: com passo 0,01, fecha 0,02 e mantém 0,03.
- A posição restante conserva o SL e TP2 colocados na entrada.
- Não abre outra posição se já existir posição no mesmo símbolo (conta Netting).
- O botão Auto Trade no painel liga/desliga a fila. Começa desligado.
- Conta Real é bloqueada no backend e novamente no conector local.

ATENÇÃO: execute primeiro na conta Demo. CFD/Forex têm risco de perda; o conector não garante execução se o mercado fechar, houver slippage, rejeição da corretora ou perda de conexão. Confira os tickets e as posições no próprio MT5.

## 1. Configurar o Render

No serviço Purple Signal, configure MT5_BRIDGE_TOKEN com uma chave forte. Use a mesma chave na primeira execução do programa. Não publique token nem senha em repositórios.

## 2. Baixar o executável

1. Abra https://github.com/cafebeatz/Purple-signal/actions
2. Abra a execução mais recente de Build PurpleSignal MT5 portable EXE e aguarde Success.
3. Em Artifacts, baixe PurpleSignal_MT5-Windows-x64 e extraia.
4. Abra PurpleSignal_MT5.exe.
5. Na primeira execução, informe o token configurado no Render e a senha da conta Demo. O programa grava .env localmente, ao lado do executável.
6. Mantenha o MetaTrader 5 aberto, conectado e com os ativos desejados no Market Watch.

A senha e o token ficam no computador local. Não envie o arquivo .env a ninguém.

## 3. Alternativa com Python

No Prompt de Comando, dentro desta pasta:

    py -m venv .venv
    .venv\Scripts\activate.bat
    py -m pip install -r requirements.txt
    copy .env.example .env
    notepad .env
    python connector.py

Preencha MT5_BRIDGE_TOKEN e MT5_PASSWORD no .env. A senha é somente a da conta Demo.

## 4. Ativar Auto Trade

1. Inicie o conector no Windows e aguarde o painel mostrar ActivTrades MT5 conectado.
2. Confira login, servidor, saldo, equity e ativos recebidos.
3. No painel Purple Signal, clique em Ativar Auto Trade Demo.
4. Para interromper novas entradas, clique em Desativar Auto Trade. A gestão de posições já abertas continua no conector para respeitar TP1/TP2/SL.

Endpoints internos do conector: heartbeat, envio de candles M1, fila de comandos e confirmação do resultado da ordem. Não insira credenciais no Render nem no GitHub.
