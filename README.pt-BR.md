# gemini-offload-mcp

**Delegue pesquisas pesadas, geração em lote paralelo, auditorias cruzadas e inspeção visual de frontend com Playwright do seu agente principal para workers Gemini Free Tier em paralelo — via MCP.**

[🇺🇸 Read in English](README.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![MCP Server](https://img.shields.io/badge/MCP-Stdio%20Server-10B981.svg)](src/gemini_offload/mcp_server.py)

---

## Por que usar o gemini-offload-mcp?

Agentes principais de programação (Antigravity, Claude Code, Cursor, Codex) são excelentes para arquitetura, leitura cirúrgica de código, terminal e refatoração — mas sua janela de contexto e sua cota custam caro. Gastar o agente principal lendo PDFs extensos, redigindo dezenas de unidades de conteúdo, inspecionando prints de tela ou rodando auditorias repetitivas consome essa cota rapidamente.

O **gemini-offload-mcp** empacota o SDK `google-genai` atrás de um **servidor MCP** enxuto (acompanhado por CLI e Skill portátil) que:

- **Distribui tarefas em paralelo por quantas chaves Gemini você configurar no `.env`** (`GEMINI_API_KEY_1..N`, `GEMINI_API_KEY_<NOME>` ou `GEMINI_API_KEYS` de projetos separados no Google AI Studio) com hot-reload em tempo real sem reiniciar o MCP, priorização das chaves mais novas (`GEMINI_OFFLOAD_KEY_ORDER=newest_first`), routers dedicados por chave e `quota_state.json` sincronizado por lock de arquivo.
- **Usa handoff por arquivo por padrão:** os workers gravam textos, JSONs, prints e relatórios completos direto em disco (`out_path` / `out_json`) e devolvem ao agente principal apenas resumos compactos e achados `critico`/`alto`.
- **Protege contra armadilhas reais do Free Tier:** sanitiza restrições de JSON Schema que geram `HTTP 400`, isola uploads da Files API por chave (cache de `46h`), impede que erros `429` do `google_search` nativo sujem o saldo dos slots normais e bloqueia anexos com segredos.
- **Audita interfaces web sem queimar tokens de visão no agente principal:** executa Playwright headless (`desktop` + `mobile`) localmente (`0` tokens), detecta overflow horizontal real no mobile usando `documentElement.clientWidth`, coleta erros de console/HTTP/imagens quebradas e opcionalmente envia os prints para a visão do Gemini `lite` devolver o veredito estruturado.

---

## Arquitetura

```mermaid
flowchart LR
    Agent["Agente Principal (Antigravity / Claude / Codex)"]
    MCP["gemini-offload-mcp MCP Server (stdio) + CLI"]
    Quota["QuotaManager & FilesCache (file lock + reset meia-noite PT)"]
    K1["Worker Chave 1 (Projeto A Free Tier)"]
    K2["Worker Chave 2 (Projeto B Free Tier)"]
    Web["Ferramentas Locais: Buscas Públicas + Playwright Headless"]
    Disk["File Handoff (out_path / audit.json / screenshots)"]

    Agent -->|"Chamadas compactas"| MCP
    MCP --> Quota
    Quota --> K1
    Quota --> K2
    MCP --> Web
    K1 --> Disk
    K2 --> Disk
    Web --> Disk
    Disk -->|"Resumo enxuto + achados critico/alto"| Agent
```

---

## Início Rápido (MCP-First)

### 1. Clonar e instalar

```bash
git clone https://github.com/DataMagno/gemini-offload-mcp.git
cd gemini-offload-mcp
python3 -m venv .venv
.venv/bin/pip install -e .
```

Para habilitar também auditoria visual web com Playwright (`gemini_offload_inspect_web` / `gemini-offload web-audit`):

```bash
.venv/bin/pip install -e ".[web]"
.venv/bin/playwright install chromium-headless-shell
```

### 2. Configurar quantas chaves Gemini quiser (de projetos separados)

> [!IMPORTANT]
> Para **multiplicar** sua cota diária do Free Tier, crie chaves (`GEMINI_API_KEY_1`, `GEMINI_API_KEY_2`, `GEMINI_API_KEY_3`, ..., `GEMINI_API_KEY_<NOME>` ou em lista `GEMINI_API_KEYS`) em **projetos distintos** no Google AI Studio (os limites são contabilizados por projeto). Novas chaves adicionadas no `.env` entram automaticamente em runtime via hot-reload e passam a ter prioridade na rotação (**mais novas primeiro**, `GEMINI_OFFLOAD_KEY_ORDER=newest_first` por padrão, ou `oldest_first` se preferir).

Salve as chaves em `~/.config/gemini-offload/.env` (recomendado, com `chmod 600` fora dos seus repositórios) ou em `./.env`:

```bash
mkdir -p ~/.config/gemini-offload
cp .env.example ~/.config/gemini-offload/.env
chmod 600 ~/.config/gemini-offload/.env
# Edite ~/.config/gemini-offload/.env e adicione GEMINI_API_KEY_1, GEMINI_API_KEY_2, GEMINI_API_KEY_3, ...
```

Valide as chaves e o paralelismo em segundos:

```bash
.venv/bin/gemini-offload quota
.venv/bin/gemini-offload list-models
.venv/bin/gemini-offload smoke-test --tier lite --parallel
```

### 3. Registrar o servidor MCP (e a Skill opcional)

Adicione `"gemini-offload"` na configuração MCP do seu host (por exemplo `~/.gemini/config/mcp_config.json`, Claude Code ou Cursor — veja [examples/mcp_config.example.json](examples/mcp_config.example.json)):

```json
{
  "mcpServers": {
    "gemini-offload": {
      "command": "/CAMINHO/ABSOLUTO/gemini-offload-mcp/.venv/bin/python",
      "args": ["-m", "gemini_offload.mcp_server"],
      "env": {
        "GEMINI_OFFLOAD_ENV_FILE": "/home/SEU_USUARIO/.config/gemini-offload/.env"
      }
    }
  }
}
```

Reinicie ou recarregue os servidores MCP no host. Sempre que você adicionar, trocar ou remover chaves no `.env`, o gemini-offload-mcp detecta a mudança (`mtime_ns` + tamanho), reconcilia `os.environ` e `quota_state.json` (via `key_hash`) e rotaciona automaticamente entre as chaves mais novas sem reiniciar o MCP.

Para ensinar o agente principal *quando* e *como* delegar para o gemini-offload-mcp economizando o máximo de contexto, copie a skill inclusa:

```bash
mkdir -p ~/.gemini/config/skills/gemini-offload
cp -r skills/gemini-offload/* ~/.gemini/config/skills/gemini-offload/
```

---

## Tools MCP Expostas

| Tool MCP | Função | Estratégia de Economia de Tokens |
| --- | --- | --- |
| `gemini_offload_quota_status` | Saldo diário (`America/Los_Angeles`) e orientação prática | Oculta o array detalhado `"slots"` por padrão (`include_slots=False`, devolvendo `"slots_count"` — redução ~90%) |
| `gemini_offload_list_models` | Confirma modelos ativos nos pools `strong` e `lite` | Retorna disponibilidade consolidada |
| `gemini_offload_list_roles` | Lista os 9 papéis pré-definidos e aliases | Referência sob demanda |
| `gemini_offload_run` | Executa 1 subagente com papel, anexos, `urls`, `web_search` e schema JSON sanitizado | Quando `out_path` é informado, grava em disco e omite o texto completo do retorno |
| `gemini_offload_batch` | Distribui lote em paralelo por todas as N chaves configuradas (priorizando as mais novas/com menos uso) | Pula arquivos válidos já existentes quando `resume=True`; devolve resumo compacto |
| `gemini_offload_review` | Revisão cruzada `adversarial`, `blind`, `editorial` ou `security` | Exige modelo diferente (`exclude_model`), grava `out_json` e retorna só contagens + `critico`/`alto` |
| `gemini_offload_web_search` | Busca técnica concorrente em MDN, Wikipedia EN/PT, DDG, StackOverflow e GitHub (+ Brave opcional) | **0 tokens Gemini**; deduplica e intercala fontes |
| `gemini_offload_inspect_web` | Captura Playwright (`desktop` + `mobile`) + telemetria DOM/console/rede + análise visual Gemini | Coleta Playwright com **0 tokens LLM**; por padrão analisa no tier `lite` e grava `audit.json` + PNGs |

---

## Papéis Embutidos (`roles`)

Aceita tanto nomes canônicos em inglês quanto aliases em português do Brasil:

| Canônico | Alias PT-BR | Temp padrão | Melhor uso |
| --- | --- | --- | --- |
| `researcher` | `pesquisador` | `0.25` | Pesquisa técnica/pedagógica separando fato de inferência |
| `architect` | `arquiteto` | `0.25` | Arquitetura, schemas, contratos e quebra de lotes |
| `writer` | `escritor` | `0.35` | Redação extensa, documentação, módulos didáticos, JSONs |
| `reviewer` | `revisor` | `0.15` | Auditoria adversarial cética com severidade e evidência |
| `validator` | `validador` | `0.10` | Validação às cegas e verificação estrita de consistência |
| `refiner` | `refinador` | `0.20` | Correções cirúrgicas e patches mínimos |
| `coder` | `codigo` | `0.20` | Geração/análise de código, casos de borda e testes |
| `extractor` | `extrator` | `0.10` | Extração fiel de PDFs, imagens, logs e URLs |
| `free` | `livre` | `0.30` | Agente neutro guiado pela sua `system_instruction` |

---

## Auditoria Frontend com Playwright (`gemini_offload_inspect_web`)

1. **Coleta determinística (`0` tokens):** abre a página (incluindo servidores locais como `http://localhost:5173`) em `desktop` (`1440×900`) e `mobile` (`390×844`), executa ações roteirizadas opcionais (clicar, preencher login mascarando segredos com `"secret": true`, aguardar seletores) e coleta:
   - Overflow horizontal mobile real via `document.documentElement.clientWidth` vs `scrollWidth` (evitando o zoom-out silencioso de `window.innerWidth`),
   - Imagens quebradas (`naturalWidth === 0`) e contagem sem `alt`,
   - Botões/links/inputs visíveis sem label acessível,
   - Erros de `console`, `pageerror`, requisições falhas e respostas HTTP `>= 400`,
   - Screenshots PNG + `telemetry.json`.
2. **Veredito multimodal enxuto:** envia os PNGs e a telemetria compacta para o Gemini (`tier="lite"` por padrão) no schema `WebAuditReport`, salvando `audit.json` e devolvendo só o veredito, `telemetry_summary` e achados `critico`/`alto`.

Com `analyze_with_gemini=False` (ou `--no-gemini`), executa apenas a coleta Playwright gastando **0** chamadas da API Gemini.

---

## Segurança e Privacidade

Consulte [SECURITY.md](SECURITY.md) para detalhes completos sobre:

- Bloqueio automático de anexos sensíveis (`.env`, `.env.*`, chaves `.pem`/`.key`/`.p12`, `id_rsa`, `id_ed25519`, `.git-credentials`, `credentials.json`, `secrets.*`, `service-account*.json`, `.aws/credentials`, `.kube/config`) validando tanto o symlink quanto o alvo real antes de tocar na API.
- Bloqueio de SSRF contra endpoints de metadados de nuvem (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`, `metadata.google.internal`, representações octais/decimais/hex e IPv4-mapped IPv6) com resolução única/pinning contra DNS rebinding em HTTP/HTTPS e guardião de rotas com checagem DNS no Playwright.
- Mascaramento automático (`***`) de campos sensíveis em ações Playwright gravadas em `telemetry.json`.

---

## Notas Reais de Cota e Uso via CLI

- **Limites nominais vs empíricos:** `GEMINI_OFFLOAD_STRONG_RPD=20` e `GEMINI_OFFLOAD_LITE_RPD=500` em [config.py](src/gemini_offload/config.py) são tetos nominais ajustáveis por `.env` conforme seu projeto no Google AI Studio; na prática do Free Tier, o pool `strong` costuma atingir `429` diário perto de **~90 chamadas totais** nas 2 chaves (~8–12 por modelo/chave), enquanto o `lite` entrega ~2.000/dia.
- **Comandos CLI úteis:** além do MCP, você pode rodar `.venv/bin/gemini-offload quota`, `web-search`, `run`, `batch`, `review --exclude-model <modelo>` (usando qualquer ID configurado em `GEMINI_OFFLOAD_STRONG_MODELS` / `GEMINI_OFFLOAD_LITE_MODELS`) e `web-audit`.

---

## Desenvolvimento e Testes

```bash
.venv/bin/pip install -e ".[dev,web]"
.venv/bin/playwright install chromium-headless-shell
.venv/bin/pytest -v tests
```

## Contribuindo

Contribuições são bem-vindas! Leia [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SECURITY.md](SECURITY.md) e [CHANGELOG.md](CHANGELOG.md) antes de abrir um pull request.

## Licença

[MIT](LICENSE)
