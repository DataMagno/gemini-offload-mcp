# Image generation for gemini-offload-mcp — design

Data: 2026-12-12
Status: aprovado para implementação

## Problema

O `gemini-offload-mcp` faz agentes Gemini pensarem barato (chaves free, rotação,
quota por `(chave, modelo)`), mas não gera imagem. Hoje a única forma de gerar arte
é chamar o Antigravity CLI (`agy`) na mão, sem controle de gasto — e o bucket
`gemini-weekly` da conta pode ser consumido por imagem sem aviso.

Queremos que os agentes orquestrados pelo MCP produzam imagem com dois níveis de
custo: rascunho barato (Cloudflare Workers AI / FLUX-1-schnell) para escolher
composição, e final caro (agy, subagente `image-generator`) só na imagem escolhida
por uma pessoa. O gasto do agy é medido de verdade pelo `agy usage --json` e pausa
a cada 5% do bucket.

## Restrições

- Publicável no GitHub (`DataMagno/gemini-offload-mcp`, MIT): sem caminho de
  usuário no código, sem segredo em repositório, configurável por env.
- Sem dependência nova obrigatória (nada de Pillow/ffmpeg/httpx). HTTP via `urllib`.
- VM de produção tem 2 GB de RAM: uma geração de agy por vez, nunca paralela.
- `agy` só roda onde está autenticado; para os testes, um `agy` falso.
- FLUX-1-schnell aceita apenas `prompt` e `steps` (sem largura/altura, sem seed
  garantido): os rascunhos são quadrados e servem para composição, não para
  proporção final. 3:4 sai no passo do agy, por instrução no prompt.

## Superfície

Tools MCP (prefixo existente `gemini_offload_`):

| Tool | Entrada | Saída |
|---|---|---|
| `gemini_offload_image_draft` | `brief`, `aspect="3:4"`, `count=20`, `notes` | `{batch_id, ready, questions[], plan, drafts[], gallery_path, drafts_today}` |
| `gemini_offload_image_render` | `decision` (JSON colado ou dict), `batch_id`, `aspect`, `max_retries=1` | `{status, path, review, budget, agy}` |
| `gemini_offload_image_quota` | — | `{window, block_used, block_size, block_index, paused, totals, bucket, next_checkpoint}` |
| `gemini_offload_image_resume` | `confirm: bool` | mesmo payload de `image_quota` |

CLI espelhada: `gemini-offload image draft|render|quota|resume`.

Motivo de 4 tools: rascunho, final, leitura de orçamento e retomada são ações
distintas com custos distintos; juntar esconderia de onde vem o gasto.

## Fluxo

1. `image_draft`: planner (tier `lite`, JSON schema) devolve
   `{ready, questions, base_prompt, negative, variations[]}`. `ready=false` ⇒
   nenhuma imagem é gerada e as perguntas voltam para o usuário. Variações precisam
   diferir em ≥2 de `{composicao, paleta, iluminacao, angulo, distancia_focal}`.
   Cada prompt tem hash; se o hash já existe no ledger, o arquivo é reaproveitado
   (`reused=true`, zero chamada).
2. FLUX gera `count` imagens (`steps` 4), salvas em `drafts/NN.jpg`, e
   `gallery.html` autocontido (base64 inline) com botões que copiam o JSON de
   decisão: `{"keep":7}`, `{"agy":12}`, `{"agy":12,"correction":"..."}`.
3. `image_render`:
   - `keep`: copia o JPEG para `final/`, registra, não toca no agy.
   - `agy`: checa orçamento, mescla prompt base + variação + correção pelo planner,
     chama `agy --add-dir <final> --dangerously-skip-permissions -p "<prompt>"`,
     mede o bucket antes/depois, revisa com visão e, se reprovar com retry
     disponível, refaz uma vez (contando cota).
   - resposta traz `status` ∈ `{ok, gerado_e_pausado, pausado, bucket_baixo, revisao_reprovada, falhou}`.

## Orçamento

- Medição: `agy usage --json` → `remaining_fraction` e `reset_time` do bucket configurado
  (default `gemini-weekly`), lido antes e depois da chamada.
- O render pago inteiro (portão → spawn → medição → commit) roda dentro de um lock
  exclusivo (`images/render.lock`), então duas sessões MCP ou um CLI concorrente não
  gastam o mesmo bloco duas vezes.
- Reserva `in_flight` gravada antes de spawnar. Se o processo morrer no meio, o próximo
  portão reconcilia a reserva órfã: mede agora, atribui o delta e pausa com
  `paused_reason=orphan_render` (ou `orphan_unmeasured` quando não dá para medir).
- Bloco: `block_used` recebe o delta medido **e** o gasto acumulado desde o início do
  bloco (`block_start_remaining − remaining`), o maior dos dois; assim uma leitura
  congelada nunca esconde gasto. Ao cruzar `BLOCK_FRACTION` (0.05), o bloco fecha,
  o estado vira `paused=true` com `paused_reason=block_consumed`, o `NOTIFY_CMD` roda
  e a resposta que trouxe a imagem já volta com `gerado_e_pausado`.
- Dois deltas zerados seguidos (medidor congelado) pausam com `degraded_measurement`.
- Anomalias nunca são mascaradas: delta negativo pausa (`negative_delta`); salto real
  de janela entre as duas leituras pausa (`window_reset`); medição indisponível pausa
  (`degraded_measurement`). `reset_time` do upstream oscila alguns minutos durante a
  janela aberta, então só conta como janela nova um salto para frente maior que 1 h —
  drift menor é a mesma janela e o delta continua válido.
- Exceção entre o portão e o commit (Ctrl-C, `OSError`, tool cancelada) ainda liquida o
  orçamento com `outcome=interrupted`, lendo o bucket uma vez: o gasto não evapora.
- Fail closed: `agy usage` indisponível ⇒ `begin` recusa (`usage_unavailable`) sem
  chamar o binário. Bucket abaixo de `MIN_REMAINING` (0.02) recusa (`bucket_low`).
- Estado corrompido, de schema desconhecido ou com tipo inválido (`block_used: "x"`)
  ⇒ `paused_reason=corrupt` até retomada explícita. Nunca reinicializa silenciosamente
  e nunca levanta exceção na leitura do orçamento.
- `status`/`quota` é somente leitura para o portão: consultar o orçamento nunca
  desfaz uma pausa.
- Pausado: `render` com `agy` é recusado sem chamar o binário; `keep` continua liberado.
- Retomada: `image_resume(confirm=true)` relê o bucket, recusa se estiver abaixo do piso
  e recusa quando nenhum bloco foi consumido (10 chamadas seguidas não liberam 50%).
  Só então zera `block_used`, incrementa `block_index` e registra no ledger quanto foi
  descartado e o bucket no momento. Sem `confirm` → `ValueError`. O bloco pode ser
  retomado dentro da mesma janela semanal (é o desenho aprovado: 5% → pausa →
  aprovação → mais 5%).
- O bloco acompanha a janela do bucket (reset quando `reset_time` avança além da
  tolerância), não o dia. Contador diário existe só como informação.
- Lock: `file_lock` + `atomic_write_json` em volta de toda leitura/escrita do estado.

## Estado

```
<cache_dir>/image_budget.json           janela, block_used, block_index, paused, totals, history[7]
<cache_dir>/images/<batch>/drafts/NN.jpg
<cache_dir>/images/<batch>/prompts.json
<cache_dir>/images/<batch>/gallery.html
<cache_dir>/images/<batch>/final/
<cache_dir>/images/ledger.jsonl         um evento por linha
```

Eventos: `draft_batch`, `draft_item`, `keep`, `agy_render`, `review`, `pause`,
`resume`.

## Configuração (env)

| Env | Default |
|---|---|
| `GEMINI_OFFLOAD_AGY_BIN` | `agy` (PATH) |
| `GEMINI_OFFLOAD_IMAGE_DIR` | `<cache_dir>/images` |
| `GEMINI_OFFLOAD_IMAGE_DRAFT_COUNT` | `20` (6–24) |
| `GEMINI_OFFLOAD_IMAGE_BLOCK_FRACTION` | `0.05` |
| `GEMINI_OFFLOAD_IMAGE_MIN_REMAINING` | `0.02` |
| `GEMINI_OFFLOAD_IMAGE_BUCKET` | `gemini-weekly` |
| `GEMINI_OFFLOAD_IMAGE_TIMEOUT_SEC` | `300` |
| `GEMINI_OFFLOAD_IMAGE_REVIEW` | `true` |
| `GEMINI_OFFLOAD_IMAGE_NOTIFY_CMD` | vazio |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | vazio (rascunho indisponível sem eles) |
| `GEMINI_OFFLOAD_FLUX_MODEL` | `@cf/black-forest-labs/flux-1-schnell` |
| `GEMINI_OFFLOAD_FLUX_STEPS` | `4` |

## Anti-lixo

Portão do plano; variações distintas; dedupe por hash; `steps=4`; revisão visual com
rubrica (mãos/anatomia, texto inventado, watermark, borda, corte, fidelidade ao
brief) reprovando abaixo de 6/10 com no máximo 1 retry; ledger auditável.

## Endurecimento (revisão adversarial)

- `batch_id` é validado por regex e precisa resolver dentro de `image_dir`; nada de
  traversal para `keep`, `--add-dir` ou ledger.
- O prompt do `agy` vai em argv (nunca `shell=True`), com o texto do usuário dentro de
  um bloco rotulado como dado e todo delimitador (`<request>`, `</request>`, `<system>`,
  …) neutralizado antes da montagem; as regras vêm antes do bloco. `--add-dir` aponta
  só para o `final/` do batch, e o arquivo de saída é um caminho absoluto explícito.
- Cada tentativa usa um nome de saída próprio (`...-retry1.png`), e o que conta como
  "imagem desta tentativa" é só arquivo que não existia antes do spawn — nunca um PNG
  da tentativa anterior. O payload de falha devolve o resultado do binário (`agy`), não
  um caminho de mentira.
- Um rascunho reaproveitado entre lotes é copiado para `drafts/` do lote atual, para que
  `keep` continue válido e dentro do batch.
- Nota de revisão fora do schema (`"9/10"`, `null`, texto) não derruba o render depois
  de pago: é lida por regex ou tratada como revisão indisponível, mantendo a imagem.
- Bytes do FLUX são checados por magic bytes e tamanho antes de virar arquivo; o que
  não for imagem é rejeitado.
- Galeria tem CSP `default-src 'none'`, escapa todo texto do modelo e monta a decisão
  só a partir do índice numérico.
- `CLOUDFLARE_API_TOKEN` tem `repr=False`; nunca é serializado em payload, log ou ledger.
- Todo payload devolve `ok: bool`, e o CLI usa esse campo para o exit code.
- Decisão é `{"keep": N}` ou `{"agy": N, "correction"?: str}` com `N` 1-based,
  validado contra `drafts[]` (nunca renumerado), rejeitando chaves desconhecidas.

## Componentes

- `image_budget.py` — leitura do `agy usage`, estado do bloco, pausa/retomada,
  notificação, ledger. Depende de `config` e `_fs`.
- `image.py` — planner, cliente FLUX (urllib, injetável), geração de galeria,
  orquestração do agy (subprocesso, injetável), revisão. Depende de
  `image_budget`, `config` e de um `run_agent` injetado (o pool real em produção).
- `config.py` — `ImageSettings` + parsing de env; `Settings` ganha
  `image`, `image_budget_path`, `image_ledger_path`.
- `mcp_server.py` / `cli.py` — só fiação: instanciar serviço e expor.

Cada componente é testável isolado: orçamento sem rede, fluxo com `agy` falso e
HTTP falso, revisão com `run_agent` falso.

## Testes

- brief vago ⇒ zero imagens e perguntas devolvidas.
- variações satisfazem a regra de diversidade; dedupe reaproveita arquivo.
- pausa exatamente ao cruzar 5%; `render` seguinte recusado; `resume` libera.
- `bucket_baixo` antes de chamar o agy; `agy usage` indisponível ⇒ 1 imagem + pausa.
- `keep` não gasta; `agy` falhando ainda mede delta.
- revisão reprovada ⇒ 1 retry ⇒ para.
- CLI e stdio MCP expõem as 4 tools (teste de fumaça).

## Fora de escopo

Normalização/upscale de imagem, presets de estilo, servidor HTTP de galeria,
seed/aspect no FLUX, backends além de agy.
