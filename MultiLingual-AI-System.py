# ==============================================================
#  ZAMBIAN FARMER AI – FINAL: NO LANGUAGE CHECK
#  Time: November 11, 2025, 10:40 PM CAT
#  Removed: fasttext → assume Bemba input
# ==============================================================

import torch, re, gradio as gr, json, os
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

print("Loading models…")

# ---------- 2. NLLB-200 Translation ----------
tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang="bem_Latn")
base_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")

class BembaTranslator:
    def __init__(self):
        self.pipe = pipeline(
            "translation",
            model=base_model,
            tokenizer=tokenizer,
            device=0 if torch.cuda.is_available() else -1,
            max_length=512
        )
    def bem_to_eng(self, txt):
        try:
            txt = str(txt)[:500]
            out = self.pipe(txt, src_lang="bem_Latn", tgt_lang="eng_Latn")
            return out[0]["translation_text"]
        except Exception as e:
            return f"[Eng trans error: {e}]"
    def eng_to_bem(self, txt):
        try:
            txt = str(txt)[:500]
            out = self.pipe(txt, src_lang="eng_Latn", tgt_lang="bem_Latn")
            return out[0]["translation_text"]
        except Exception as e:
            return f"[BEMBA TRANS ERROR: {e}]"

translator = BembaTranslator()

# ---------- 3. Concept Extraction ----------
ALL_LOCATIONS = ["Lusaka", "Mongu", "Chipata", "Kitwe", "Solwezi"]
ALL_SUPPLIERS = ["Zamseed", "AgroDeal", "FarmSupply", "LocalDealer"]

def extract_concepts(text):
    c = {"product": "", "price": "", "location": "", "supplier": ""}
    txt = str(text).lower()
    if "fertilizer" in txt or "fetereza" in txt:
        c["product"] = "fertilizer"
    m = re.search(r'K\d+', str(text))
    if m: c["price"] = m.group()
    for loc in ALL_LOCATIONS:
        if loc.lower() in txt:
            c["location"] = loc
            break
    for sup in ALL_SUPPLIERS:
        if sup.lower() in txt:
            c["supplier"] = sup
            break
    return c

# ---------- 4. Graph DB ----------
class GraphDB:
    def __init__(self):
        self.data = {}
        self.file = "graph_data.json"
        self.load()
    def load(self):
        if os.path.exists(self.file):
            try:
                with open(self.file, 'r') as f:
                    self.data = json.load(f)
            except: pass
    def save(self):
        try:
            with open(self.file, 'w') as f:
                json.dump(self.data, f)
        except: pass
    def update(self, prod, price, loc, sup=None):
        key = f"{prod}_{loc}"
        self.data[key] = f"{price}/50kg at {sup or 'local'} in {loc}"
        self.save()
    def query(self, prod, loc=None):
        key = f"{prod}_{loc or 'any'}"
        return self.data.get(key, "No data found.")

graph = GraphDB()

# Seed data
if "fertilizer_Lusaka" not in graph.data:
    graph.update("fertilizer", "K450", "Lusaka", "Zamseed")
    graph.update("fertilizer", "K420", "Mongu", "AgroDeal")
    graph.update("fertilizer", "K410", "Chipata")

print(f"Graph ready with {len(graph.data)} locations!")

# ---------- 5. Reasoning ----------
def reason_with_rlm(eng_query, facts):
    return f"[Reasoning] Based on latest data: {facts}. Best option: buy now."

# ---------- 6. MAIN PIPELINE (NO LANGUAGE CHECK) ----------
def ask_bemba_ai(bemba_query: str, uploaded_file=None):
    file_msg = ""
    eng_answer = ""
    bem_answer = ""

    # ---- File Upload + AUTO-CLEAR ----
    if uploaded_file is not None:
        try:
            if isinstance(uploaded_file, bytes):
                content = uploaded_file.decode("utf-8")
            else:
                content = uploaded_file.read().decode("utf-8")
            lines = [l.strip() for l in content.split('\n') if l.strip()]
            updated = 0
            for line in lines:
                if "fetereza" in line.lower() or "fertilizer" in line.lower():
                    c = extract_concepts(line)
                    if c["price"] and c["location"]:
                        graph.update("fertilizer", c["price"], c["location"], c.get("supplier"))
                        updated += 1
            file_msg = f"Updated graph with {updated} new prices!\n"
        except Exception as e:
            file_msg = f"File error: {e}\n"

    # ---- Query (ASSUME BEMBA) ----
    if bemba_query and str(bemba_query).strip():
        clean_query = str(bemba_query).strip()
        try:
            eng_query = translator.bem_to_eng(clean_query)
            c = extract_concepts(clean_query)
            product = c["product"] or "fertilizer"
            location = c["location"]
            facts = graph.query(product, location)
            eng_answer = reason_with_rlm(eng_query, facts)
            bem_answer = translator.eng_to_bem(eng_answer)
        except Exception as e:
            eng_answer = f"Error: {e}"
            bem_answer = f"Palabipo: {e}"
    else:
        if not file_msg:
            eng_answer = "Please type a question."
            bem_answer = "Chonde buzeni."

    final_eng = file_msg + eng_answer
    final_bem = bem_answer

    return final_eng, final_bem, None  # Clear file

# ---------- 7. Gradio Interface ----------
with gr.Blocks(title="Zambian Farmer AI") as demo:
    gr.Markdown("# Bemba AI for Zambian Farmers")
    gr.Markdown("Ask in **Bemba**, get **English + Bemba** answers.")

    with gr.Row():
        with gr.Column(scale=2):
            txt_in = gr.Textbox(label="Question (Bemba)", placeholder="Nifuna fetereza ku Kitwe...", lines=2)
            file_in = gr.File(label="Upload Price Log (.txt)", file_types=[".txt"], type="binary")
            btn = gr.Button("Ask AI", variant="primary")
        with gr.Column(scale=2):
            eng_out = gr.Textbox(label="English Answer", lines=3)
            bem_out = gr.Textbox(label="Bemba Answer", lines=3)

    btn.click(
        fn=ask_bemba_ai,
        inputs=[txt_in, file_in],
        outputs=[eng_out, bem_out, file_in]
    )

    gr.Examples(
        examples=[
            ["Nifuna fetereza ku Kitwe. Kodi ndi motani?", None],
            ["Nifuna fetereza ku Solwezi.", None]
        ],
        inputs=[txt_in, file_in]
    )

print("Launching...")
demo.launch(share=True, debug=False)
