# 🛡️ Refund Adjudication Studio: Air-Gapped RAFT (RAG + QLoRA) Ablation Platform

<video src="RAG_LoRA.mp4" controls width="100%"></video>

[![Watch Demo](https://shields.io▶_Watch_End--to--End_Demo-RAG__LoRA.mp4-blue?style=for-the-badge)](RAG_LoRA.mp4)
![Python](https://shields.io)
![PyTorch](https://shields.io)
![HuggingFace](https://shields.io)
![ChromaDB](https://shields.io)
![Docker](https://shields.io)


> **🎥 Demo Walkthrough:** Click **[`RAG LoRA.mp4`](./RAG%20LoRA.mp4)** above to watch the full 5-stage pipeline run locally on an **NVIDIA RTX 3070 Ti**—from seeding conflicting refund policies and training a 4-bit QLoRA Student model to toggling **RAG** and **LoRA** independently in real time.

---

## 1. The Business Problem: Why RAG Alone or LoRA Alone Fails

In customer support, finance operations, and compliance workflows, companies face a costly dilemma when automating policy decisions with Small Language Models (`0.5B–1.5B`):

| Approach | How It Works | Why It Fails in Production |
| :--- | :--- | :--- |
| **RAG Alone** *(Base SLM + Vector DB)* | Injects retrieved policy chunks into an untrained small model (`Qwen2.5-1.5B`). | **Distractor Confusion & Broken Formatting:** When ChromaDB retrieves overlapping rules (*15% restocking fee on opened headphones* vs. *100% defective refund* vs. *VIP waiver*), small untrained models blend numbers, hallucinate exceptions, and break structured response templates. |
| **LoRA Alone** *(Fine-Tuned SLM, No Vector DB)* | Trains the model on historical refund tickets and company response formats. | **Stale Rules & Blind Guessing:** Marketing campaigns, flash-sale exclusions, and restocking fees change every week. Without RAG, a static fine-tuned model guesses blindly from outdated weights—costing the company real money on invalid refunds. |
| **RAFT (RAG + QLoRA Together)** *(This System)* | **RAG** supplies live policy facts at runtime; **LoRA** trains the compact Student how to read policy tables, filter distractors, and enforce strict 3-line verdicts. | **Zero-Loss, Zero-Retraining Automation:** Operations teams drop updated policy PDFs into ChromaDB anytime with **zero retraining**, while the local LoRA-tuned model enforces exact math, citation discipline, and brand tone—100% air-gapped with zero cloud API leakage. |

---

## 2. System Architecture & 5-Stage MLOps Pipeline

Built with **NiceGUI + Vue 3**, **ChromaDB**, **Ollama**, and **Hugging Face (`transformers`, `peft`, `trl`, `bitsandbytes`)**, the application implements a quality-gated **Retrieval-Augmented Fine-Tuning (RAFT)** studio:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  STAGE 0: Pipeline Configuration & SLA Quality Gates                         │
│  • Select Teacher LLMs (Ollama) & Compact Student (Qwen2.5-0.5B / 1.5B)      │
│  • Set Loss Gate (<= 2.5), Model Size Budget (<= 3500 MB), & Latency SLA     │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  STAGE 1: Persistent Knowledge Base (ChromaDB + all-MiniLM-L6-v2)            │
│  • One-click seed of 5 conflicting 2026 Refund Clauses OR multi-PDF upload   │
│  • Indexes tagged chunks ([Refund_Policy_c1] .. [c5]) for live RAG lookup    │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  STAGE 2: RAFT Synthetic Data & 4-Bit QLoRA Fine-Tuning                      │
│  • Teacher generates realistic customer inquiries + 3-line cited verdicts    │
│  • Shuffles 1 Oracle Policy + 2 Distractor Policies per training prompt      │
│  • Fine-tunes Student via NF4 QLoRA (r=16) + mixed RAG/blind format prompts  │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  STAGE 3: Weight Merging & Packaging Gate                                    │
│  • Merges LoRA adapters into standalone FP16 weights (merge_and_unload)      │
│  • Enforces disk footprint gate before unlocking Stage 4 inference           │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  STAGE 4: Interactive RAG vs. LoRA Ablation Arena                            │
│  • Independent ON/OFF toggles for RAG (ChromaDB) & LoRA (Fine-Tuned Weights) │
│  • Verifies latency SLA, word count, and mandatory [Policy_ID] grounding     │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Core Use Case: Automated Customer Refund & RMA Adjudication

When a customer submits an ambiguous refund inquiry—such as *"I bought wireless headphones 10 days ago at regular price, opened the box, and want a 100% refund because I don't like the color"*—the system evaluates it against 5 overlapping corporate policy rules:

1. **`[Refund_Policy_c1]` Unopened Items:** 30-day window, 100% full refund.
2. **`[Refund_Policy_c2]` Opened Electronics & Headphones:** 14-day window with a **mandatory 15% restocking fee**.
3. **`[Refund_Policy_c3]` Defective / DOA Items:** 30-day window, 100% refund + free return shipping.
4. **`[Refund_Policy_c4]` Black Friday & Flash Sale:** Final sale (`0%` refund, optional `10%` store credit).
5. **`[Refund_Policy_c5]` VIP Platinum Members:** 45-day window + restocking fee waived.

### Stage 4 Ablation Matrix (Observed Behavior)

| RAG Switch | LoRA Switch | Active Mode | Result on Opened Headphones Query |
| :---: | :---: | :--- | :--- |
| **OFF** | **OFF** | Untrained Base Model (Blind) | Guesses generic policies without company rules or strict 3-line structure. |
| **ON** | **OFF** | **RAG Only** (Base Model + ChromaDB) | Sees the `15%` rule alongside `100%` defective/unopened distractors; prone to mixing numbers or drifting from the 3-line audit format. |
| **OFF** | **ON** | **LoRA Only** (Fine-Tuned Weights, No DB) | Outputs the clean 3-line structure (`1. [Verdict & Math]`, `2. [Policy Reason]`, `3. [Next Step]`), **but cannot verify live policy numbers** because no documents were retrieved. |
| **ON** | **ON** | **Full RAFT (RAG + LoRA)** | **RAG** retrieves `[Refund_Policy_c2]`; **LoRA** filters out the defective/VIP distractors, applies the `15%` restocking fee (`85%` partial refund), and cites `[Refund_Policy_c2]` accurately. |

---

## 4. Adapting This Platform to Other Real Business Use Cases

Because **document storage (RAG)** and **reasoning/formatting behavior (LoRA)** are cleanly decoupled, this exact codebase can be re-targeted to other high-value business domains simply by uploading domain PDFs in **Stage 1** and updating the 3-line output template in **Stage 2**:

* **🏛️ Regulatory & IT Security Compliance Auditing (e.g., HKSAR S17 / AML-KYC):**
  * **RAG PDFs:** Government IT security circulars (S17), cryptographic standards, and AML customer due-diligence thresholds.
  * **LoRA Behavior:** Audits system configs or transaction alerts, filters out non-applicable tier rules, and outputs a `PASS / FAIL` verdict citing exact clause numbers.
* **🏥 Multi-Branch Clinic Booking & Staff Roster Allocation:**
  * **RAG PDFs:** Weekly practitioner shift rosters, room equipment matrices, and corporate insurance co-pay schedules.
  * **LoRA Behavior:** Converts unstructured WhatsApp booking messages into strict JSON calendar & reminder payloads while preventing double-bookings across branches.
* **🚚 Cross-Border Customs & Freight HS-Code / Tariff Classification:**
  * **RAG PDFs:** Live customs tariff schedules, dangerous-goods battery permits, and regional embargo circulars.
  * **LoRA Behavior:** Parses raw supplier packing notes into valid EDI/JSON customs declarations with up-to-date duty percentages.
* **📋 PMO Change Control & Vendor SOW Governance:**
  * **RAG PDFs:** Project governance charters, Earned Value (CPI/SPI) thresholds, and signed vendor Statements of Work.
  * **LoRA Behavior:** Evaluates mid-project Change Requests, separates Contingency vs. Management Reserve rules, and routes escalations to the Change Control Board (CCB).
* **⚙️ Self-Hosted CI/CD Build Failure & DevSecOps Gatekeeper:**
  * **RAG PDFs:** Approved Golden Docker base-image catalogs and Kubernetes admission policies.
  * **LoRA Behavior:** Reads raw build failure logs inside air-gapped runners and outputs compliant YAML remediation patches.

---

## 5. Quick Start (Docker GPU Deployment)

### Prerequisites
* Windows 11 / Linux with **NVIDIA GPU** (tested on RTX 3070 Ti 8GB VRAM)
* **Docker Desktop** (WSL 2 backend + NVIDIA Container Toolkit)
* **Ollama** running locally on port `11434` (`OLLAMA_HOST=0.0.0.0`) with a Teacher model pulled (e.g., `ollama pull qwen2.5:3b` or `deepseek-v3.1`)

### Project Structure
```text
├── app.py                        # NiceGUI 5-stage UI, ChromaDB RAG, QLoRA trainer & ablation switches
├── qa_panel.vue                  # Vue 3 component for live side-by-side synthetic Q&A inspection
├── Dockerfile                    # PyTorch CUDA 11.8 + gcc/Triton + Python ML stack
├── docker-compose.yml            # GPU passthrough, host Ollama bridge & persistent volumes
├── requirements.txt              # Python dependencies
└── RAG LoRA.mp4                  # Full end-to-end video demonstration
```

### Build & Run
```bash
# 1. Build and start the GPU container
docker compose up -d --build

# 2. Open the web studio in your browser
# http://localhost:8089

# 3. Stop / restart later without rebuilding
docker compose stop
docker compose start
```
