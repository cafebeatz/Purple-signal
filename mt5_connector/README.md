# Purple Signal — ponte local ActivTrades MetaTrader 5

Esta ponte roda no Windows onde o MT5 já está instalado. Ela abre uma conexão HTTPS de saída para o Render e publica dados reais da conta Demo: saldo, equity, posições e candles M1 fechados dos símbolos visíveis no Market Watch.

**Segurança desta versão:** somente leitura. O script não envia, altera nem fecha ordens. Ele recusa contas que não sejam Demo, o servidor diferente de \`ActivTradesMarkets-Server\` ou modo diferente de Netting. A senha fica somente no arquivo local \`.env\`, que não deve ser enviado ao GitHub.

## 1. Configurar o Render

No serviço \`purple-signal-analyst-api\`, adicione a variável:

- Nome: \`MT5_BRIDGE_TOKEN\`
- Valor: gere uma chave forte no Prompt de Comando do Windows com:

\`\`\`cmd
py -c "import secrets; print(secrets.token_urlsafe(48))"
\`\`\`

Copie o valor gerado para o Render. Salve a variável e aguarde o deploy ficar Live. Use exatamente a mesma chave no arquivo local \`.env\`.

## 2. Preparar o Windows (Prompt de Comando)

Abra o **Prompt de Comando (cmd)**, entre na pasta \`mt5_connector\` e execute:

\`\`\`cmd
py -m venv .venv
.venv\\Scripts\\activate.bat
py -m pip install -r requirements.txt
copy .env.example .env
notepad .env
\`\`\`

No arquivo \`.env\`, preencha \`MT5_BRIDGE_TOKEN\` com a mesma chave do Render e \`MT5_PASSWORD\` com a senha da conta Demo. Não compartilhe esse arquivo.

## 3. Preparar o MetaTrader 5

1. Abra o MetaTrader 5 e entre na conta ActivTrades Demo.
2. Confirme servidor \`ActivTradesMarkets-Server\` e modo Netting.
3. Adicione ao Market Watch os ativos que deseja analisar.
4. Deixe o terminal aberto e conectado.

## 4. Iniciar a ponte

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
