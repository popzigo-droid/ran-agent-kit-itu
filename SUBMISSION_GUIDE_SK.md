# Sprievodca odovzdaním — Zindi / ITU AI Agents for RAN Challenge

> **Stav Brány 1 (overené 26. 12. 2026):** **`GO` pre jednotlivca zo Slovenska.**  
> **Tvrdá `Zero-Naivety` poznámka:** Balík `ran-agent-kit` je **100 % offline, bezplatný (0 €), deterministický architektonický a simulačný základ** (`42/42` testov `PASS`). **Nie je sám o sebe finálnym `submission.csv` súborom pre Zindi** — pre ostré odovzdanie treba prihlásiť účet na Zindi, napojiť povinný model **`Qwen3.6-35B-A3B`** na živé API simulátora **`Giulia`** a overiť záznamy skriptom `trace_contract.py`.

---

## 1. Overené oficiálne údaje súťaže

- **Oficiálna URL súťaže (Zindi):** <https://zindi.world/competitions/ai-agents-for-ran-challenge>
- **Oficiálne štartovacie materiály (Hugging Face):** <https://huggingface.co/datasets/netop/AI-Agents-for-RAN-Challenge>  
  *(obsahuje `problems.json`, `react_agent.py`, `trace_contract.py`, `sample_submission.csv`)*
- **Organizátori a partneri:** Zindi, ITU (International Telecommunication Union / AI for Good), GSMA, IEEE, podpora Huawei.
- **Dátum otvorenia:** 27. november 2026
- **Konečná uzávierka:** **5. február 2027 (22:00 UTC)**
- **Etapy súťaže:**
  1. `Stage 1` — Open Development (otvorený vývoj a priebežné overovanie)
  2. `Stage 2` — Verified Competition (dvojtýždňové overované súťaženie)
  3. `Stage 3` — Agent Final (testovanie na neviditeľných privátnych scenároch)
- **Prezentácia víťazov:** MWC Barcelona 2027 (1.–4. marca 2027)

## 2. Rozpis cien (`€30,000 EUR` headline pool)

| Poradie | Priama finančná cena | Podmienený cestovný grant (MWC Barcelona) |
|---|---:|---:|
| **1. miesto** | **€10,000** | do €3,500 |
| **2. miesto** | **€5,000** | do €3,500 |
| **3. miesto** | **€2,500** | do €3,500 |
| **4. miesto** | **€1,500** | — |
| **5. miesto** | **€1,000** | — |
| **Spolu priame ceny** | **€20,000** | podmienené cestovné granty top 3 |

## 3. Oprávnenosť pre jednotlivca zo Slovenska a kľúčové pravidlá

- **Krajina / účasť:** **Otvorené globálne vrátane Slovenska** (jednotlivec alebo tím do 4 členov; vylúčené sú iba sankcionované krajiny).
- **Povinný základný model:** Výlučne **`Qwen3.6-35B-A3B`** (35B MoE, ~3B aktívnych parametrov). Použitie iného modelu alebo miešanie výstupov z viacerých rôznych behov vedie k diskvalifikácii.
- **Open-source pravidlo (`Cost-First`):** Povolené sú iba **open-source jazyky a nástroje**. Platené služby a skúšobné verzie vyžadujúce platobnú kartu sú zakázané.
- **Prostredie `Giulia`:** 1 zdieľaný API kľúč na súťažiaceho / tím s denným limitom simulácií (20 štruktúrovaných RAN úloh + privátne testovacie scenáre).
- **Auditný kontrakt (`trace_contract.py`):** Povinné odovzdať štruktúrované odpovede + **kompletné konverzačné tracey** (text uvažovania `Qwen3.6-35B-A3B`, tool calls, tool responses, finálna odpoveď) z jedného reprodukovateľného behu. Top súťažiaci musia do **24 hodín** od výzvy dodať reprodukovateľný zdrojový kód.

## 4. Hodnotiace metriky a tie-breaker

1. **Hlavné skóre:** Úspešnosť riešenia RAN úloh (správnosť diagnóz/odpovedí a splnenie výkonnostných KPI prahov pri simuláciách).
2. **Tie-breaker v `Agent Final` (pri rovnakom skóre rozhoduje efektivita):**
   1. Menší počet spustených simulácií (`sim_calls`)
   2. Menší počet volaní nástrojov (`tool_calls`)
   3. Menší počet vstupných a výstupných tokenov (`input_tokens` + `output_tokens`)

*(Preto `ran-agent-kit` počíta a minimalizuje presne tieto veličiny: v offline benchmarku priemerne `1.00` sim call a `3.00` tool calls na epizódu, pričom `SafeActionPolicyAgent` blokuje nebezpečné zmeny parametrov ešte pred spustením drahej simulácie.)*

## 5. `Cost-First (0 €)` plán pre povinný model `Qwen3.6-35B-A3B`

| Možnosť | Cena | Praktická použiteľnosť |
|---|---:|---|
| **Lokálna 4-bit kvantizácia (GGUF / EXL2 cez `llama.cpp` / `Ollama` / `vLLM`)** | **0 €** (len lokálna elektrina) | Vyžaduje ~20–24 GB VRAM (vhodné pre GPU zostavu s 24 GB VRAM alebo unified memory). Na 4 GB GPU sa 35B model nezmestí. |
| **Bezplatný open-source / komunitný OpenAI-compatible tier (bez platobnej karty)** | **0 €** | Overiť aktuálne limity pred použitím — nesmie vyžadovať platobnú kartu ani platený plán (inak porušuje pravidlá súťaže). |
| **Platené cloudové API / prenájom GPU** | **> 0 €** | **Pravidlá súťaže ich výslovne zakazujú** a porušujú aj náš `Cost-First` princíp pri 0 € tržbách. |

## 6. Čo sme už pripravili a overili offline

V priečinku `ran-agent-kit/` je hotový MIT balík (`0` externých runtime závislostí):
- `ran_kit/schema.py` — typované 3GPP / O-RAN KPI, ANR vzťahy, konfigurácie a SLA mantinely.
- `ran_kit/simulator.py` — deterministický 7-bunkový 5G NR simulátor so 6 reálnymi scenármi + normal.
- `ran_kit/agents.py` — 3-agentová pipeline (`TelemetryAnomalyAgent` -> `RootCauseDiagnosticAgent` -> `SafeActionPolicyAgent`) + `OpenAICompatibleLLMReasoner` adapter pre `Qwen3.6-35B-A3B`.
- `ran_kit/trace_adapter.py` — export auditných JSONL traceov.
- `ran_kit/eval_harness.py` — offline benchmark s exportom JSON + Markdown reportu.
- `tests/` — **42 unit testov (`42 passed`, `EXIT=0`)**.

**Výsledok offline benchmarku (105 epizód, 15 × 7 tried, `seed=42`):**
- Accuracy (7 tried): **`100.00%`**
- Macro-F1 (6 poruchových/opt kategórií): **`1.0000`**
- Nočná úspora energie v klastri: **`15.46%`** (celkovo `2.37%`)
- Novovytvorené SLA porušenia: **`0.00%`** (`75 -> 15` epizód s SLA porušením; ostalo len 15 `prb_congestion` epizód po 1 malom bezpečnom kroku `CIO -2.0 dB`)
- Latencia rozhodovania: priemer **`9.682 ms`**, p95 **`13.172 ms`**

## 7. Konkrétne kroky pre Šéfa do uzávierky (5. 2. 2027)

1. Otvoriť <https://zindi.world/competitions/ai-agents-for-ran-challenge>, zaregistrovať / prihlásiť sa do súťaže ako jednotlivec zo SR a **vyžiadať si osobný `Giulia` API kľúč** (heslo, 2FA a potvrdenie pravidiel vykonáva Šéf osobne).
2. Stiahnuť oficiálny dataset z <https://huggingface.co/datasets/netop/AI-Agents-for-RAN-Challenge> (`problems.json`, `react_agent.py`, `trace_contract.py`, `sample_submission.csv`).
3. Rozhodnúť, kde pobeží povinný `Qwen3.6-35B-A3B` (ideálne lokálne v 4-bit kvantizácii na 24 GB VRAM bez poplatkov; nepoužívať platené služby).
4. Zabalenie nášho `TelemetryAnomalyAgent`, `RootCauseDiagnosticAgent` a `SafeActionPolicyAgent` ako deterministických Python nástrojov (`tool functions`) okolo oficiálnej `react_agent.py` slučky s `Qwen3.6-35B-A3B` — agent tak ušetrí simulácie a tokeny (hlavný tie-breaker!).
5. Spustiť **jeden čistý, reprodukovateľný beh** na všetkých 20 úlohách, overiť formát pomocou **`trace_contract.py`** a odovzdať súbor na Zindi **najneskôr 24–48 h pred 5. 2. 2027 22:00 UTC** (rezerva na prípadnú validáciu traceu).
6. Archivovať kompletný kód, seedy a logy kvôli povinnej 24-hodinovej lehote na code review.
