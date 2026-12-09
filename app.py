import requests
import torch
import asyncio
import gc
import os
import re
import subprocess
import time
import random
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions
from datasets import Dataset
from nicegui import ui, run, events
from nicegui.element import Element
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from peft import LoraConfig, get_peft_model, PeftModel
from trl import SFTTrainer, SFTConfig

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
ADAPTER_DIR = "./refund-student-lora"
STANDALONE_DIR = "./refund-student-standalone"
CHROMA_DIR = "./refund-chroma-db"
COLLECTION_NAME = "company_refund_policies"


# ---------------------------------------------------------------------------
# Vue Frontend Component Binding (Loads qa_panel.vue)
# ---------------------------------------------------------------------------
class QaPanel(Element, component="qa_panel.vue"):
    def __init__(self) -> None:
        super().__init__()
        self._props["items"] = []

    def set_items(self, rows: list[dict]) -> None:
        self._props["items"] = list(rows)
        self.update()


# ---------------------------------------------------------------------------
# Vector DB (RAG) Manager for Refund Policies
# ---------------------------------------------------------------------------
def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=emb_fn,
    )


def sanitize_doc_name(filename: str) -> str:
    base = os.path.splitext(filename)[0]
    return re.sub(r"[^a-zA-Z0-9_-]", "_", base)[:40]


def get_kb_stats() -> dict:
    collection = get_chroma_collection()
    data = collection.get()
    metadatas = data.get("metadatas") or []
    doc_counts = {}
    for meta in metadatas:
        src = meta.get("source", "unknown")
        doc_counts[src] = doc_counts.get(src, 0) + 1
    return {"total_chunks": len(data.get("ids") or []), "documents": doc_counts}


def clear_kb() -> None:
    collection = get_chroma_collection()
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])


def seed_default_refund_policies() -> dict:
    """Seeds realistic multi-clause refund policies with tricky overlapping conditions."""
    policies = [
        (
            "Standard_Refund_Policy_2026.pdf",
            "Section 1 - Unopened Items: Customers may return unopened items in original sealed packaging within 30 days of delivery for a 100% full refund with zero restocking fee.",
        ),
        (
            "Standard_Refund_Policy_2026.pdf",
            "Section 2 - Opened Electronics & Headphones: Opened working electronics, earbuds, and headphones returned within 14 days are subject to a mandatory 15% restocking fee. After 14 days, non-defective opened audio items are non-refundable.",
        ),
        (
            "Defective_DOA_Warranty_2026.pdf",
            "Section 3 - Defective or Damaged on Arrival (DOA): Any item with a verified hardware defect or shipping damage reported within 30 days qualifies for a 100% full refund or free replacement, with return shipping fees waived.",
        ),
        (
            "Flash_Sale_Promo_Terms_2026.pdf",
            "Section 4 - Black Friday & Flash Sale Items: All items purchased under Flash Sale or clearance promo codes are FINAL SALE. Non-defective change-of-mind returns are strictly rejected (0% refund), though a 10% store credit voucher may be offered.",
        ),
        (
            "VIP_Platinum_Exceptions_2026.pdf",
            "Section 5 - VIP Platinum Tier Members: Verified VIP Platinum members receive an extended 45-day return window and have the 15% restocking fee waived on opened electronics once per calendar quarter.",
        ),
    ]

    collection = get_chroma_collection()
    clear_kb()

    ids = [f"Refund_Policy_c{i+1}" for i in range(len(policies))]
    docs = [p[1] for p in policies]
    metas = [{"source": p[0], "chunk_num": i + 1} for i, p in enumerate(policies)]
    collection.add(documents=docs, ids=ids, metadatas=metas)
    return get_kb_stats()


def ingest_pdf_to_vectordb(pdf_bytes: bytes, filename: str, chunk_size: int = 450, overlap: int = 60) -> dict:
    safe_name = sanitize_doc_name(filename)
    temp_path = f"./temp_{safe_name}_{int(time.time())}.pdf"
    with open(temp_path, "wb") as f:
        f.write(pdf_bytes)

    try:
        reader = PdfReader(temp_path)
        full_text = ""
        for page_num, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            full_text += f"\n[Page {page_num}] {txt}"
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    words = full_text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk_text = " ".join(words[i : i + chunk_size]).strip()
        if len(chunk_text) > 40:
            chunks.append(chunk_text)

    if not chunks:
        raise ValueError(f"No readable text extracted from '{filename}'.")

    collection = get_chroma_collection()
    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    ids = [f"{safe_name}_c{idx+1}" for idx in range(len(chunks))]
    metadatas = [{"source": filename, "chunk_num": idx + 1} for idx in range(len(chunks))]
    collection.add(documents=chunks, ids=ids, metadatas=metadatas)
    return {"filename": filename, "new_chunks": len(chunks), "kb_stats": get_kb_stats()}


def retrieve_rag_context(query: str, top_k: int = 3) -> list[dict]:
    collection = get_chroma_collection()
    total = collection.count()
    if total == 0:
        return []
    results = collection.query(query_texts=[query], n_results=min(top_k, total))
    retrieved = []
    if results["documents"] and results["documents"][0]:
        for doc, doc_id, meta in zip(results["documents"][0], results["ids"][0], results["metadatas"][0]):
            retrieved.append({"id": doc_id, "source": meta.get("source", "unknown"), "text": doc})
    return retrieved


def format_context_block(chunks: list[dict]) -> str:
    return "\n\n".join(f"--- POLICY [{c['id']}] ({c['source']}) ---\n{c['text']}" for c in chunks)


# ---------------------------------------------------------------------------
# Helper Callbacks & Utilities
# ---------------------------------------------------------------------------
class TimeBudgetCallback(TrainerCallback):
    def __init__(self, max_seconds: int, log_fn):
        self.max_seconds = max_seconds
        self.log_fn = log_fn
        self.start_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if (time.time() - self.start_time) >= self.max_seconds:
            self.log_fn(f"   [Time Guard] Reached Stage 0 training limit ({self.max_seconds}s). Stopping early.")
            control.should_training_stop = True


def get_ollama_models():
    try:
        res = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        if res.status_code == 200:
            models = [m["name"] for m in res.json().get("models", [])]
            if models:
                return models
    except Exception:
        pass
    return ["qwen2.5:3b"]


def get_folder_size_mb(folder_path: str) -> float:
    total_bytes = 0
    for dirpath, _, filenames in os.walk(folder_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.exists(fp):
                total_bytes += os.path.getsize(fp)
    return total_bytes / (1024 * 1024)


# ---------------------------------------------------------------------------
# Stage 2 Backend: RAFT Training (RAG Retrieval + LoRA Behavior)
# ---------------------------------------------------------------------------
def run_raft_refund_training(cfg: dict, log_fn, update_ui_fn) -> dict:
    collection = get_chroma_collection()
    all_docs = collection.get()
    doc_texts = all_docs.get("documents") or []
    doc_ids = all_docs.get("ids") or []
    doc_metas = all_docs.get("metadatas") or []

    if len(doc_texts) < 2:
        raise RuntimeError("Vector DB needs at least 2 policy chunks. Load default policies or upload PDFs in Stage 1 first!")

    qa_pairs = []
    asked_history = []
    sdg_start = time.time()

    log_fn(f"[1/4] Generating RAFT Refund Scenarios from {len(doc_texts)} Vector DB Policy Chunks...")
    log_fn(f"      Customer Simulator: {cfg['q_model']} | Refund Auditor Teacher: {cfg['a_model']}")

    for i in range(1, cfg["target_pairs"] + 1):
        if (time.time() - sdg_start) >= cfg["max_qa_sec"]:
            log_fn(f"   [Time Guard] Hit Q&A time limit ({cfg['max_qa_sec']}s) at {len(qa_pairs)} pairs.")
            break

        oracle_idx = (i - 1) % len(doc_texts)
        oracle_chunk = {
            "id": doc_ids[oracle_idx],
            "source": doc_metas[oracle_idx].get("source", "policy"),
            "text": doc_texts[oracle_idx],
        }
        avoid_text = "\n".join(f"- {q}" for q in asked_history[-8:]) or "None yet"

        # 1. Generate realistic customer refund inquiry matching the Oracle clause
        q_prompt = (
            f"You are an online shopper requesting a refund from customer support.\n"
            f"Write ONE realistic 1-to-2 sentence customer refund request with specific details (days since purchase, item condition, promo/tier) "
            f"that directly triggers this specific company refund rule:\n"
            f"Rule: {oracle_chunk['text']}\n\n"
            f"Do NOT repeat these already-used messages:\n{avoid_text}\n"
            f"Output ONLY the customer message."
        )
        q_res = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": cfg["q_model"], "prompt": q_prompt, "options": {"temperature": 0.7, "num_predict": 110}, "stream": False},
            timeout=120,
        )
        q_res.raise_for_status()
        question = q_res.json()["response"].strip().strip('"')
        asked_history.append(question)

        # 2. Simulate Live RAG Retrieval (1 Oracle clause + 2 Distractor clauses from ChromaDB)
        retrieved_chunks = retrieve_rag_context(question, top_k=3)
        if not any(c["id"] == oracle_chunk["id"] for c in retrieved_chunks):
            retrieved_chunks[-1] = oracle_chunk
        random.shuffle(retrieved_chunks)
        context_block = format_context_block(retrieved_chunks)

        # 3. Teacher LLM generates strict 3-line Refund Adjudication citing exact Policy ID
        a_prompt = (
            f"You are a senior Refund Adjudication Auditor. Evaluate the customer's refund request using ONLY the Retrieved Policies below.\n"
            f"Ignore distractor policies. Follow this EXACT 3-line output example:\n\n"
            f"1. [Verdict & Math]: PARTIAL_REFUND - 85% refund (15% restocking fee) per [Refund_Policy_c2].\n"
            f"2. [Policy Reason]: Opened working electronics returned within 14 days are subject to a mandatory 15% restocking fee.\n"
            f"3. [Next Step]: Reply with your order number to receive an RMA return label, and thank you for shopping with us!\n\n"
            f"Now adjudicate the request below in the EXACT same 3-line format (use APPROVED, PARTIAL_REFUND, or REJECTED, and cite [{oracle_chunk['id']}]):\n"
            f"{context_block}\n\n"
            f"Customer Request: {question}"
        )
        a_res = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": cfg["a_model"], "prompt": a_prompt, "options": {"temperature": 0.0, "num_predict": 180}, "stream": False},
            timeout=120,
        )
        a_res.raise_for_status()
        answer = a_res.json()["response"].strip()


        qa_pairs.append({
            "id": i,
            "concept": f"Oracle Rule: [{oracle_chunk['id']}]",
            "question": question,
            "context": context_block,
            "answer": answer,
        })
        update_ui_fn(qa_pairs)
        log_fn(f"   Captured RAFT Pair {i}/{cfg['target_pairs']} [{oracle_chunk['id']}] ({time.time() - sdg_start:.1f}s)")

    if not qa_pairs:
        raise RuntimeError("No RAFT pairs generated before timeout.")

    # 4. Train Student Model with QLoRA on [Retrieved Policy Context + Customer Request -> Cited Verdict]
    log_fn(f"[2/4] Loading Base Student ({cfg['student_base']}) in 4-bit QLoRA...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg["student_base"])
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["student_base"], quantization_config=bnb_config, device_map="auto"
    )
    lora_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_r"] * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    repeat_factor = max(1, (cfg["max_steps"] * 2) // len(qa_pairs) + 1)
    train_data = []
    for idx, item in enumerate(qa_pairs * repeat_factor):
        # Every 4th example teaches the exact 3-line format when RAG is OFF (no Retrieved Policies block),
        # so toggling "LoRA ONLY" in Stage 4 keeps clean 3-line headers instead of hallucinating garbage tags.
        if idx % 4 == 0:
            user_text = f"Customer Request: {item['question']}"
            clean_blind_ans = re.sub(r"\s*per\s*\[[^\]]+\]", " (No policy document provided)", item["answer"])
        else:
            user_text = f"Retrieved Policies:\n{item['context']}\n\nCustomer Request: {item['question']}"
            clean_blind_ans = item["answer"]

        train_data.append({
            "prompt": (
                f"<|im_start|>system\nYou are a refund compliance agent. Evaluate requests strictly using retrieved policies and cite policy IDs.<|im_end|>\n"
                f"<|im_start|>user\n{user_text}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            ),
            "completion": f"{clean_blind_ans}<|im_end|>",
        })

    log_fn(f"[3/4] Fine-Tuning Student with LoRA (Steps: {cfg['max_steps']}, Time Cap: {cfg['max_train_sec']}s)...")
    train_start = time.time()
    trainer = SFTTrainer(
        model=model,
        train_dataset=Dataset.from_list(train_data),
        callbacks=[TimeBudgetCallback(cfg["max_train_sec"], log_fn)],
        args=SFTConfig(
            output_dir=ADAPTER_DIR,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            max_steps=cfg["max_steps"],
            learning_rate=3e-4,
            logging_steps=10,
            bf16=True,
            optim="paged_adamw_8bit",
            max_length=1024,
        ),
    )
    train_output = trainer.train()
    train_elapsed = time.time() - train_start
    final_loss = float(train_output.training_loss)

    passed_loss = final_loss <= cfg["pass_max_loss"]
    log_fn(f"[4/4] Training Finished in {train_elapsed:.1f}s | Final Loss: {final_loss:.4f} (Target <= {cfg['pass_max_loss']})")

    if passed_loss:
        model.save_pretrained(ADAPTER_DIR)  # type: ignore
        tokenizer.save_pretrained(ADAPTER_DIR)  # type: ignore
        log_fn(f"   [GATE PASSED] Saved RAFT LoRA adapter to {ADAPTER_DIR}.")

    else:
        log_fn(f"   [GATE FAILED] Final loss {final_loss:.4f} exceeded threshold {cfg['pass_max_loss']}.")

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    return {"passed": passed_loss, "final_loss": final_loss, "train_elapsed": train_elapsed, "pairs_count": len(qa_pairs)}


# ---------------------------------------------------------------------------
# Stage 3 Backend: Merge LoRA Adapter into Standalone Model
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Stage 3 Backend: Merge LoRA Adapter into Standalone Model (Instrumented)
# ---------------------------------------------------------------------------
def run_merge_pipeline(cfg: dict, log_fn) -> dict:
    t0 = time.perf_counter()

    def emit(msg: str):
        elapsed = time.perf_counter() - t0
        full_msg = f"[{elapsed:6.2f}s] {msg}"
        print(full_msg, flush=True)
        try:
            log_fn(full_msg)
        except Exception as e:
            print(f"[UI log error] {e}", flush=True)

    emit(f"START Stage 3 | ADAPTER_DIR={ADAPTER_DIR} | STANDALONE_DIR={STANDALONE_DIR}")

    if not os.path.exists(ADAPTER_DIR):
        emit("ERROR: ADAPTER_DIR missing!")
        raise FileNotFoundError(f"{ADAPTER_DIR} not found. Complete Stage 2 training first!")

    emit(f"Adapter files found: {os.listdir(ADAPTER_DIR)}")
    emit(f"CUDA available: {torch.cuda.is_available()} | PyTorch threads: {torch.get_num_threads()}")

    emit(f"[1/6] Loading tokenizer from {cfg['student_base']}...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["student_base"])
    emit("[1/6] Tokenizer loaded successfully.")

    emit(f"[2/6] Loading 16-bit Base Student ({cfg['student_base']}) on CPU...")
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["student_base"],
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    emit("[2/6] Base model loaded into CPU RAM.")

    emit("[3/6] Loading PeftModel adapter onto base model...")
    peft_model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    emit("[3/6] PeftModel attached. Running merge_and_unload()...")
    merged = peft_model.merge_and_unload()
    emit("[3/6] merge_and_unload() completed!")

    emit(f"[4/6] Saving merged model & tokenizer to {STANDALONE_DIR}...")
    os.makedirs(STANDALONE_DIR, exist_ok=True)
    merged.save_pretrained(STANDALONE_DIR)
    emit("[4/6] Model weights saved. Saving tokenizer...")
    tokenizer.save_pretrained(STANDALONE_DIR)
    emit("[4/6] Tokenizer saved.")

    emit("[5/6] Cleaning up RAM & CUDA cache...")
    del base_model, peft_model, merged
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    emit("[5/6] Memory cleanup complete.")

    size_mb = get_folder_size_mb(STANDALONE_DIR)
    passed_size = size_mb <= cfg["max_model_size_mb"]
    emit(f"Standalone Model Size: {size_mb:.1f} MB (Limit: <= {cfg['max_model_size_mb']} MB)")

    if not passed_size:
        emit("[SIZE GATE FAILED] Model exceeds Stage 0 size budget!")
        return {"passed": False, "size_mb": size_mb}

    emit(f"[6/6] Writing Modelfile for '{cfg['deploy_name']}'...")
    modelfile_path = os.path.join(STANDALONE_DIR, "Modelfile")
    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(
            f"FROM {os.path.abspath(STANDALONE_DIR)}\n"
            f'SYSTEM "You are a refund compliance agent. Evaluate requests strictly using retrieved policies and cite policy IDs."\n'
            f"PARAMETER temperature 0.1\n"
        )
    emit(f"[6/6] Modelfile written to {modelfile_path}. Running `ollama create` (timeout=60s)...")

    try:
        proc = subprocess.Popen(
            ["ollama", "create", cfg["deploy_name"], "-f", modelfile_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        start_ollama = time.perf_counter()
        while True:
            line = proc.stdout.readline()
            if line:
                emit(f"   [ollama] {line.strip()}")
            if proc.poll() is not None:
                break
            if (time.perf_counter() - start_ollama) > 60:
                emit("   [TIMEOUT] `ollama create` exceeded 60s! Killing process...")
                proc.kill()
                break

        if proc.returncode == 0:
            emit(f"SUCCESS! Deployed '{cfg['deploy_name']}' to Ollama.")
        else:
            emit(f"[Note] `ollama create` ended with code {proc.returncode}. Stage 4 will serve HF weights directly.")
    except Exception as e:
        emit(f"[Note] Ollama CLI skipped ({e}). Stage 4 will serve HF weights directly.")

    emit("DONE Stage 3.")
    return {"passed": True, "size_mb": size_mb}


# ---------------------------------------------------------------------------
# Stage 4 Backend: Ablation Inference (Independent RAG & LoRA Switches)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Stage 4 Backend: Ablation Inference (Independent RAG & LoRA Switches)
# ---------------------------------------------------------------------------
def run_ablation_inference(cfg: dict, question: str, use_rag: bool, use_lora: bool) -> dict:
    # 1. Determine Model Weights (LoRA Fine-Tuned vs Untrained Base Model)
    if use_lora:
        if not os.path.exists(STANDALONE_DIR):
            raise FileNotFoundError("LoRA Standalone model missing! Complete Stages 2 & 3 first, or turn OFF the LoRA switch.")
        model_path = STANDALONE_DIR
        model_label = f"LoRA Fine-Tuned Student ({STANDALONE_DIR})"
    else:
        model_path = cfg["student_base"]
        model_label = f"Untrained Base Model ({cfg['student_base']})"

    # 2. Determine Context Injection (RAG ON vs RAG OFF)
    t_rag = time.perf_counter()
    if use_rag:
        retrieved_chunks = retrieve_rag_context(question, top_k=3)
        if not retrieved_chunks:
            raise RuntimeError("RAG is ON, but Vector DB is empty! Seed or upload policies in Stage 1 first.")
        context_block = format_context_block(retrieved_chunks)
        user_prompt = f"Retrieved Policies:\n{context_block}\n\nCustomer Request: {question}"
    else:
        retrieved_chunks = []
        user_prompt = f"Customer Request: {question}"
    rag_ms = (time.perf_counter() - t_rag) * 1000 if use_rag else 0.0

    # 3. Run Inference
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, device_map="auto")

    if use_rag and retrieved_chunks:
        top_id = retrieved_chunks[0]["id"]
        sys_prompt = (
            f"You are a refund compliance agent. Evaluate requests strictly using the retrieved policies "
            f"in the exact 3-line format (1. [Verdict & Math]:, 2. [Policy Reason]:, 3. [Next Step]:) "
            f"and always cite [{top_id}]."
        )
    else:
        sys_prompt = (
            "You are a refund compliance agent. Reply in the exact 3-line format: "
            "1. [Verdict & Math]:, 2. [Policy Reason]:, 3. [Next Step]:."
        )

    prompt = (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    t_llm = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=240,
            do_sample=False,
            repetition_penalty=1.15,
        )
    llm_ms = (time.perf_counter() - t_llm) * 1000

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).split("assistant\n")[-1].strip()

    del model
    torch.cuda.empty_cache()

    total_ms = rag_ms + llm_ms
    word_count = len(answer.split())
    has_citation = any(c["id"] in answer for c in retrieved_chunks) if use_rag else ("_c" in answer)
    passed_latency = total_ms <= cfg["test_max_latency_ms"]
    passed_length = word_count >= cfg["test_min_words"]

    return {
        "answer": answer,
        "model_label": model_label,
        "retrieved_chunks": retrieved_chunks,
        "rag_ms": rag_ms,
        "llm_ms": llm_ms,
        "total_ms": total_ms,
        "word_count": word_count,
        "has_citation": has_citation,
        "passed": passed_latency and passed_length and has_citation,
    }



# ---------------------------------------------------------------------------
# NiceGUI 5-Tab Application
# ---------------------------------------------------------------------------
@ui.page("/")
def main_page():
    ui.colors(primary="#2563eb", secondary="#475569", accent="#10b981")

    ui.add_head_html("""
        <style>
            .nicegui-content {
                padding: 0 !important;
                gap: 0 !important;
            }
            .q-page-container {
                padding-top: 0 !important;
            }
            .q-tab__label {
                font-size: 0.82rem !important;
                font-weight: 600 !important;
            }
        </style>
    """)

    with ui.element("header").classes("w-full flex items-center justify-center relative bg-slate-900 text-white px-6 py-2"):
        ui.label("Refund Adjudication Studio (RAG vs. LoRA Ablation Demo)").classes("text-base font-bold text-center")
        ui.badge("Interactive RAG / LoRA Toggle", color="green").classes("hidden md:inline-flex absolute right-4")

    available_models = get_ollama_models()
    default_q_model = available_models[0]
    default_a_model = available_models[1] if len(available_models) > 1 else available_models[0]

    with ui.column().classes("w-full max-w-7xl mx-auto px-4 pt-1 pb-4 gap-1"):
        with ui.tabs().props("dense no-caps outside-arrows mobile-arrows align=justify").classes(
                "w-full bg-slate-50 rounded-t-lg border border-b-0") as tabs:
            tab0 = ui.tab("0. Setup & Limits")
            tab1 = ui.tab("1. Refund Policy KB (RAG)")
            tab2 = ui.tab("2. Train Logic (LoRA)")
            tab3 = ui.tab("3. Merge & Size")
            tab4 = ui.tab("4. Live Test (Switches)")

        with ui.tab_panels(tabs, value=tab0).classes("w-full border rounded-b-lg px-4 pt-2 pb-4 shadow-sm bg-white"):
            # ================= STAGE 0 =================
            with ui.tab_panel(tab0).classes("p-0"):
                ui.label("Stage 0: Pipeline Configuration & Quality Gate Thresholds").classes("text-xl font-semibold")
                ui.label(
                    "Configure how RAG stores live company refund policies while LoRA trains a compact Student model to adjudicate requests in a strict 3-line format."
                ).classes("text-sm text-gray-600 mb-4")

                with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4"):
                    with ui.card().classes("p-4 border shadow-none bg-slate-50"):
                        ui.label("1. AI Roles & Trainee Size").classes("font-bold text-slate-800 mb-2")
                        q_model_sel = ui.select(available_models, value=default_q_model, label="Customer Simulator (Ollama)").classes("w-full")
                        a_model_sel = ui.select(available_models, value=default_a_model, label="Refund Auditor Teacher (Ollama)").classes("w-full")
                        student_base_sel = ui.select(
                            ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"],
                            value="Qwen/Qwen2.5-1.5B-Instruct",
                            label="Trainee AI Model (HF)",
                        ).classes("w-full")
                        lora_rank_num = ui.number(label="LoRA Rank (r)", value=16, min=4, max=64, step=4).classes("w-full")

                    with ui.card().classes("p-4 border shadow-none bg-slate-50"):
                        ui.label("2. Practice Scenarios & Time").classes("font-bold text-slate-800 mb-2")
                        target_pairs_num = ui.number(label="Refund Training Scenarios", value=15, min=2, max=50).classes("w-full")
                        max_qa_sec_num = ui.number(label="Max SDG Time (s)", value=240, min=30, max=1800).classes("w-full")
                        max_steps_num = ui.number(label="QLoRA Training Steps", value=80, min=10, max=300).classes("w-full")
                        max_train_sec_num = ui.number(label="Max Training Time (s)", value=180, min=30, max=1800).classes("w-full")

                    with ui.card().classes("p-4 border shadow-none bg-slate-50"):
                        ui.label("3. Quality & Size Gates").classes("font-bold text-slate-800 mb-2")
                        pass_max_loss_num = ui.number(label="Pass Gate: Max Loss", value=2.5, min=0.1, max=10.0, step=0.1).classes("w-full")
                        max_size_mb_num = ui.number(label="Pass Gate: Max App Size (MB)", value=3500, min=200, max=5000).classes("w-full")
                        deploy_name_inp = ui.input(label="Saved Model Name", value="refund-auditor:0.5b").classes("w-full")

                    with ui.card().classes("p-4 border shadow-none bg-slate-50"):
                        ui.label("4. Live Test SLA Criteria").classes("font-bold text-slate-800 mb-2")
                        test_max_latency_num = ui.number(label="Max Reply Speed (ms)", value=12000, min=100, max=30000).classes("w-full")
                        test_min_words_num = ui.number(label="Minimum Reply Words", value=12, min=3, max=100).classes("w-full")

                    def read_cfg() -> dict:
                        return {
                            "q_model": q_model_sel.value,
                            "a_model": a_model_sel.value,
                            "student_base": student_base_sel.value,
                            "lora_r": int(lora_rank_num.value),
                            "target_pairs": int(target_pairs_num.value),
                            "max_qa_sec": int(max_qa_sec_num.value),
                            "max_steps": int(max_steps_num.value),
                            "max_train_sec": int(max_train_sec_num.value),
                            "pass_max_loss": float(pass_max_loss_num.value),
                            "max_model_size_mb": float(max_size_mb_num.value),
                            "deploy_name": deploy_name_inp.value.strip(),
                            "test_max_latency_ms": float(test_max_latency_num.value),
                            "test_min_words": int(test_min_words_num.value),
                        }

                    ui.button(
                        "Save Config & Go to Stage 1 (RAG Policy DB) →",
                        on_click=lambda: (ui.notify("Stage 0 Config Active!", type="positive"), tabs.set_value(tab1)),
                    ).classes("mt-4")

            # ================= STAGE 1: REFUND POLICY VECTOR DB =================
            # ================= STAGE 1: REFUND POLICY VECTOR DB =================
            with ui.tab_panel(tab1).classes("p-0"):
                ui.label("Stage 1: Company Refund Policy Knowledge Base (RAG Vector DB)").classes("text-xl font-semibold")
                ui.label(
                    "Seed our built-in 2026 Refund Policies (with conflicting Opened Electronics, Defective DOA, Flash Sale, and VIP rules) or upload your own PDFs."
                ).classes("text-sm text-gray-600 mb-3")

                kb_status = ui.badge("Vector DB Status: Checking...", color="grey").classes("mb-2")
                kb_display = ui.markdown("").classes("w-full p-4 bg-slate-50 border rounded mb-4 text-sm")

                def refresh_kb():
                    stats = get_kb_stats()
                    if stats["total_chunks"] == 0:
                        kb_status.set_text("Vector DB: Empty")
                        kb_status.props("color=grey")
                        kb_display.set_content("*No policies loaded yet. Click 'Load Default 2026 Refund Policies' or upload a PDF below.*")
                    else:
                        kb_status.set_text(f"READY: {stats['total_chunks']} Policy Chunks Indexed")
                        kb_status.props("color=green")
                        lines = [f"**Active ChromaDB Refund Rules (`{CHROMA_DIR}`)** — **{stats['total_chunks']}** chunks:\n"]
                        for doc, cnt in stats["documents"].items():
                            lines.append(f"- 📄 **`{doc}`** ({cnt} clauses)")
                        kb_display.set_content("\n".join(lines))

                refresh_kb()

                def on_seed_policies():
                    seed_default_refund_policies()
                    refresh_kb()
                    ui.notify("Loaded 5 conflicting 2026 Refund Policy clauses into ChromaDB!", type="positive")

                def on_clear_policies():
                    clear_kb()
                    refresh_kb()
                    ui.notify("Cleared all policies from ChromaDB.", type="warning")

                async def on_upload_pdf(e: events.UploadEventArguments):
                    kb_status.set_text(f"Indexing '{e.name}'...")
                    kb_status.props("color=blue")
                    try:
                        res = await run.io_bound(ingest_pdf_to_vectordb, e.content.read(), e.name)
                        refresh_kb()
                        ui.notify(f"Added '{res['filename']}' ({res['new_chunks']} chunks)!", type="positive")
                    except Exception as ex:
                        kb_status.set_text("Upload Error")
                        kb_status.props("color=red")
                        ui.notify(f"Error: {ex}", type="negative")

                with ui.row().classes("w-full items-center gap-3 mb-4"):
                    ui.button("Load Default 2026 Refund Policies (Quick Demo)", on_click=on_seed_policies, color="primary")
                    ui.button("Clear Vector DB", on_click=on_clear_policies, color="red").props("outline")

                ui.upload(
                    label="Or Add Additional Refund Policy PDF(s) (.pdf)",
                    auto_upload=True,
                    multiple=True,
                    on_upload=on_upload_pdf,
                ).props("accept=.pdf").classes("w-full max-w-xl")

            # ================= STAGE 2: TRAIN LORA =================
            with ui.tab_panel(tab2).classes("p-0"):
                ui.label("Stage 2: Train Student on Refund Adjudication Behavior (RAFT = RAG Context + LoRA)").classes("text-lg font-semibold")
                ui.label(
                    "Teaches the small Student model HOW to read retrieved policy clauses, ignore distractors, calculate restocking fees, and output a strict 3-line verdict."
                ).classes("text-sm text-gray-600 mb-3")

                with ui.row().classes("w-full items-center gap-4 mb-3"):
                    stage2_btn = ui.button("Run Stage 2 (Generate Refund Scenarios & Train LoRA)")
                    stage2_status = ui.badge("Status: Waiting to run", color="grey")

                with ui.tabs().props("align=left dense").classes("w-full bg-slate-100 rounded-t-lg") as inner_tabs:
                    inner_qa_tab = ui.tab("Training Examples (Customer Request + Retrieved Clauses -> 3-Line Verdict)")
                    inner_log_tab = ui.tab("Status & Execution Logs")

                with ui.tab_panels(inner_tabs, value=inner_qa_tab).classes("w-full border border-t-0 rounded-b-lg p-4 bg-white"):
                    with ui.tab_panel(inner_qa_tab).classes("p-0"):
                        qa_vue_panel = QaPanel().classes("w-full")
                    with ui.tab_panel(inner_log_tab).classes("p-0"):
                        stage2_log = ui.log(max_lines=45).classes("w-full h-64 bg-slate-950 text-green-400 font-mono text-xs p-3 rounded")

                async def on_run_stage2():
                    stage2_btn.disable()
                    stage2_log.clear()
                    qa_vue_panel.set_items([])
                    stage2_status.set_text("Status: Generating RAFT Data & Training LoRA...")
                    stage2_status.props("color=blue")

                    pending_logs = []
                    latest_qa = {"items": None}

                    def thread_log(msg: str):
                        print(msg, flush=True)
                        pending_logs.append(msg)

                    def thread_qa(items: list):
                        latest_qa["items"] = list(items)

                    def flush_ui():
                        while pending_logs:
                            stage2_log.push(pending_logs.pop(0))
                        if latest_qa["items"] is not None:
                            qa_vue_panel.set_items(latest_qa["items"])
                            latest_qa["items"] = None

                    poller = ui.timer(0.2, flush_ui)
                    try:
                        cfg = read_cfg()
                        res = await run.io_bound(run_raft_refund_training, cfg, thread_log, thread_qa)
                        flush_ui()
                        if res["passed"]:
                            stage2_status.set_text(f"PASSED (Loss: {res['final_loss']:.4f} <= {cfg['pass_max_loss']})")
                            stage2_status.props("color=green")
                            ui.notify("Stage 2 LoRA Training Passed!", type="positive")
                        else:
                            stage2_status.set_text(f"FAILED GATE (Loss: {res['final_loss']:.4f})")
                            stage2_status.props("color=red")
                    except Exception as e:
                        flush_ui()
                        stage2_log.push(f"ERROR: {e}")
                        stage2_status.set_text("Status: Error (Check Logs)")
                        stage2_status.props("color=red")
                        inner_tabs.set_value(inner_log_tab)
                    finally:
                        poller.cancel()
                        stage2_btn.enable()

                stage2_btn.on_click(on_run_stage2)

            # ================= STAGE 3: MERGE & CHECK SIZE =================
            with ui.tab_panel(tab3).classes("p-0"):
                ui.label("Stage 3: Merge LoRA Weights into Standalone Student & Verify Size").classes("text-xl font-semibold")
                ui.label("Merges the trained LoRA adapter into standalone weights so Stage 4 can switch between Base Model and LoRA Model.").classes("text-sm text-gray-600 mb-3")

                stage3_status = ui.badge("Status: Waiting for Stage 2", color="grey").classes("mb-2")
                stage3_log = ui.log(max_lines=100).classes("w-full h-64 bg-slate-950 text-sky-400 font-mono text-xs p-3 rounded")


                async def on_run_stage3():
                    stage3_btn.disable()
                    stage3_log.clear()
                    stage3_status.set_text("Status: Merging & Verifying Size...")
                    stage3_status.props("color=blue")

                    pending_logs = []
                    def thread_log(msg: str):
                        pending_logs.append(msg)
                    def flush_ui():
                        while pending_logs:
                            stage3_log.push(pending_logs.pop(0))

                    poller = ui.timer(0.2, flush_ui)
                    try:
                        cfg = read_cfg()
                        res = await run.io_bound(run_merge_pipeline, cfg, thread_log)
                        flush_ui()
                        if res["passed"]:
                            stage3_status.set_text(f"PACKAGED ({res['size_mb']:.1f} MB <= {cfg['max_model_size_mb']} MB)")
                            stage3_status.props("color=green")
                            ui.notify("Standalone LoRA Student Ready!", type="positive")
                        else:
                            stage3_status.set_text(f"SIZE GATE FAILED ({res['size_mb']:.1f} MB)")
                            stage3_status.props("color=red")
                    except Exception as e:
                        flush_ui()
                        stage3_log.push(f"ERROR: {e}")
                        stage3_status.set_text("Status: Error")
                        stage3_status.props("color=red")
                    finally:
                        poller.cancel()
                        stage3_btn.enable()

                stage3_btn = ui.button("Run Stage 3 (Merge & Package)", on_click=on_run_stage3, color="accent").classes("mt-4")

            # ================= STAGE 4: LIVE TEST WITH RAG & LORA SWITCHES =================
                # ================= STAGE 4: LIVE TEST WITH RAG & LORA SWITCHES =================
            # ================= STAGE 4: LIVE TEST WITH RAG & LORA SWITCHES =================
            with ui.tab_panel(tab4).classes("p-0"):
                ui.label("Stage 4: Live Refund Test — Independent RAG & LoRA Switches").classes(
                    "text-xl font-semibold")
                ui.label(
                    "Toggle RAG and LoRA independently to compare: (1) RAG Only = Has policy text but weak reading/format; (2) LoRA Only = Nice 3-line format but guesses blind without policy facts; (3) Both ON = Accurate verdict + citations.").classes(
                    "text-sm text-gray-600 mb-3")

                with ui.card().classes("w-full p-4 mb-3 bg-slate-100 border shadow-none"):
                    with ui.row().classes("w-full items-center justify-between flex-wrap gap-4"):
                        with ui.row().classes("items-center gap-6"):
                            rag_switch = ui.switch("RAG (ChromaDB Policy Lookup)", value=True).classes(
                                "font-bold text-blue-800")
                            lora_switch = ui.switch("LoRA (Fine-Tuned Student Weights)", value=True).classes(
                                "font-bold text-emerald-800")
                        mode_badge = ui.badge("Active Mode: BOTH RAG + LoRA (Full RAFT)", color="green").classes(
                            "text-xs px-3 py-1")

                def update_mode_badge():
                    r, l = rag_switch.value, lora_switch.value
                    if r and l:
                        mode_badge.set_text(
                            "Active Mode: BOTH RAG + LoRA (Live Policy Facts + Trained 3-Line Adjudication)")
                        mode_badge.props("color=green")
                    elif r and not l:
                        mode_badge.set_text("Active Mode: RAG ONLY (Live Policy Facts + Untrained Base Model)")
                        mode_badge.props("color=blue")
                    elif not r and l:
                        mode_badge.set_text(
                            "Active Mode: LoRA ONLY (Blind Guess Without Policies + Trained 3-Line Format)")
                        mode_badge.props("color=orange")
                    else:
                        mode_badge.set_text("Active Mode: NEITHER (Blind Guess + Untrained Base Model)")
                        mode_badge.props("color=grey")

                rag_switch.on_value_change(update_mode_badge)
                lora_switch.on_value_change(update_mode_badge)

                test_q_input = ui.textarea(
                    label="Customer Refund Inquiry",
                    value="Hi, I bought wireless headphones 10 days ago at regular price. I opened the box and tried them on, they work fine, I just don't like the color. Can I get a full 100% refund?",
                ).props("rows=2").classes("w-full")

                with ui.row().classes("w-full items-center gap-4 my-2"):
                    test_btn = ui.button("Run Stage 4 Test with Selected Switches")
                    stage4_badge = ui.badge("Evaluation Gate: Not Tested", color="grey")
                    metrics_label = ui.label("").classes("text-xs font-mono text-slate-600")

                with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 gap-4 mt-2"):
                    with ui.card().classes("p-4 bg-slate-50 border shadow-none"):
                        ui.label("RAG Input Context (Injected Policies)").classes("font-bold text-slate-800 mb-2")
                        rag_box = ui.markdown(
                            "*Retrieved policy clauses will appear here when RAG is ON...*").classes("text-xs")

                    with ui.card().classes("p-4 bg-emerald-50/30 border border-emerald-200 shadow-none"):
                        ui.label("Model Reply Output").classes("font-bold text-slate-900 mb-2")
                        answer_box = ui.markdown("*Refund adjudication reply will appear here...*").classes(
                            "text-sm")

                async def on_run_stage4():
                    test_btn.disable()
                    answer_box.set_content("Running inference...")
                    rag_box.set_content("Checking RAG switch...")
                    await asyncio.sleep(0.05)
                    try:
                        cfg = read_cfg()
                        res = await run.io_bound(
                            run_ablation_inference,
                            cfg,
                            test_q_input.value,
                            rag_switch.value,
                            lora_switch.value,
                        )
                        metrics_label.set_text(
                            f"Model: {res['model_label']} | RAG: {res['rag_ms']:.0f} ms | LLM: {res['llm_ms']:.0f} ms | "
                            f"Total: {res['total_ms']:.0f} ms | Citation Found: {'YES' if res['has_citation'] else 'NO'}"
                        )
                        if res["passed"]:
                            stage4_badge.set_text("PASSED SLA & GROUNDING CHECK")
                            stage4_badge.props("color=green")
                        else:
                            stage4_badge.set_text("FAILED SLA OR MISSING POLICY CITATION")
                            stage4_badge.props("color=red")

                        if rag_switch.value and res["retrieved_chunks"]:
                            chunks_md = "\n\n".join(
                                f"**`[{c['id']}]`** *({c['source']})*: {c['text']}"
                                for c in res["retrieved_chunks"]
                            )
                            rag_box.set_content(chunks_md)
                        else:
                            rag_box.set_content(
                                "**[RAG SWITCH IS OFF]** — No policies retrieved from ChromaDB. The model is answering completely blind from its weights!"
                            )

                        clean_answer = re.sub(r"^\s*#{1,6}\s*", "", res["answer"], flags=re.MULTILINE)
                        clean_answer = clean_answer.replace("_", r"\_")
                        clean_answer = re.sub(r"\s+(?=[1-4]\s*[\.\-\)])", "\n\n", clean_answer)
                        clean_answer = re.split(r"\n+\s*4\s*[\.\-\)]", clean_answer)[0].strip()
                        answer_box.set_content(clean_answer)

                    except Exception as e:
                        stage4_badge.set_text("ERROR")
                        stage4_badge.props("color=red")
                        answer_box.set_content(f"**Error:** {e}")
                    finally:
                        test_btn.enable()


                test_btn.on_click(on_run_stage4)

if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="Refund Adjudication Studio (RAG vs LoRA Switches)", port=8089, reload=False, show=True)
