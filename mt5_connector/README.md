# Purple Signal — ponte local ActivTrades MetaTrader 5

Esta ponte roda no Windows onde o MT5 já está instalado. Ela abre uma conexão HTTPS de saída para o Render e publica dados reais da conta Demo: saldo, equity, posições e candles M1 fechados dos símbolos visíveis no Market Watch.

**Segurança desta versão:** somente leitura. O script não envia, altera nem fecha ordens. Ele recusa contas que não sejam Demo, o servidor diferente de \`ActivTradesMarkets-Server\` ou modo diferente de Netting. A senha fica somente no arquivo local \`.env\`, que não deve ser enviado ao GitHub.

## 1. Baixar o executável portátil (sem instalar Python)\n\n1. Abra a aba [Actions do GitHub](https://github.com/cafebeatz/Purple-signal/actions).\n2. Entre na execução mais recente de **Build PurpleSignal MT5 portable EXE** e aguarde ficar verde (Success).\n3. Em **Artifacts**, baixe `PurpleSignal_MT5-Windows-x64` e extraia o ZIP.\n4. Dê dois cliques em `PurpleSignal_MT5.exe`. Na primeira execução, informe o token do Render e a senha Demo. A configuração será salva em `.env` na mesma pasta do executável.\n5. Nas próximas vezes, basta abrir o `.exe`; mantenha o MetaTrader 5 aberto e conectado.\n\nO executável é gerado automaticamente pelo GitHub Actions para Windows 64-bit. A senha e o token são digitados localmente e não são enviados ao GitHub.\n\n## 2. Configurar o Render

No serviço \`purple-signal-analyst-api\`, adicione a variável:

- Nome: \`MT5_BRIDGE_TOKEN\`
- Valor: gere uma chave forte no Prompt de Comando do Windows com:

\`\`\`cmd
py -c "import secrets; print(secrets.token_urlsafe(48))"
\`\`\`

Copie o valor gerado para o Render. Salve a variável e aguarde o deploy ficar Live. Use exatamente a mesma chave no arquivo local \`.env\`.

## 3. Preparar o Windows manualmente (alternativa com Python)

Abra o **Prompt de Comando (cmd)**, entre na pasta \`mt5_connector\` e execute:

\`\`\`cmd
py -m venv .venv
.venv\\Scripts\\activate.bat
py -m pip install -r requirements.txt
copy .env.example .env
notepad .env
\`\`\`

No arquivo \`.env\`, preencha \`MT5_BRIDGE_TOKEN\` com a mesma chave do Render e \`MT5_PASSWORD\` com a senha da conta Demo. Não compartilhe esse arquivo.

## 4. Preparar o MetaTrader 5

1. Abra o MetaTrader 5 e entre na conta ActivTrades Demo.
2. Confirme servidor \`ActivTradesMarkets-Server\` e modo Netting.
3. Adicione ao Market Watch os ativos que deseja analisar.
4. Deixe o terminal aberto e conectado.

## 5. Iniciar a ponte manualmente

Com o ambiente virtual ativo, execute:

\`\`\`cmd
python connector.py
\`\`\`

O terminal mostrará o heartbeat e os símbolos enviados. O painel autenticado pode consultar:

- \`GET /api/mt5/status\`
- \`GET /api/mt5/candles/{symbol}\`

Os candles enviados são M1 fechados (não incluem a vela em formação). A ponte envia até 120 candles por símbolo.

## Limites desta etapa

- O scanner principal ainda não consome automaticamente este feed MT5.
- Nenhuma ordem é enviada; o retorno da API informa \`orders_enabled: false\`.
- A execução MT5 exige um módulo separado para ordens CFD/Forex, controle de duplicidade, volume, stops, TP e reconciliação de posições.
- O volume de referência de 0,05 lote e a estratégia Fibonacci ficam como configuração pretendida, mas não habilitam execução nesta etapa.
