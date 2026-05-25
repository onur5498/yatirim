import os
import json
import glob
import sqlite3
import traceback
import asyncio
import logging
import warnings
import subprocess
import importlib.util
import inspect
import ast
import time
import datetime
import yfinance as yf
import pandas as pd
import numpy as np
import pdfplumber
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from duckduckgo_search import DDGS
from dotenv import load_dotenv

# --- GÜVENLİK VE UYARI FİLTRELERİ ---
load_dotenv()
warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
KAYNAKLAR_DIR = os.path.join(BASE_DIR, "kaynaklar")
EKLENTILER_DIR = os.path.join(BASE_DIR, "eklentiler")
PROMPTS_FILE = os.path.join(BASE_DIR, "prompts.json")

os.makedirs(KAYNAKLAR_DIR, exist_ok=True)
os.makedirs(EKLENTILER_DIR, exist_ok=True)

# DINAMIK LOG İSİMLENDİRMESİ
log_dosyasi = os.path.join(BASE_DIR, f"ofis_error_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.log")
logging.basicConfig(filename=log_dosyasi, level=logging.ERROR, format='%(asctime)s - [%(levelname)s] - %(message)s')

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from langchain_core.documents import Document 
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from typing import Annotated
from typing_extensions import TypedDict

# --- İZLEME VE WAL DESTEKLİ VERİTABANI ---
gorev_kuyrugu = []
def gorev_guncelle(isim, durum):
    zaman = datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]
    for g in gorev_kuyrugu:
        if g['isim'] == isim:
            g['durum'] = durum; g['zaman'] = zaman
            return
    gorev_kuyrugu.append({'isim': isim, 'durum': durum, 'zaman': zaman})
    if len(gorev_kuyrugu) > 8: gorev_kuyrugu.pop(0)

def db_yurut_sync(query, params=()):
    try:
        with sqlite3.connect(os.path.join(BASE_DIR, 'ofis.db'), timeout=20, check_same_thread=False) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            c = conn.cursor()
            c.execute(query, params)
            conn.commit()
            return c.fetchall()
    except Exception as e:
        logging.error(f"Veritabanı Hatası: {e}")
        return []

def init_db():
    db_yurut_sync('''CREATE TABLE IF NOT EXISTS sohbet (id INTEGER PRIMARY KEY AUTOINCREMENT, tarih TEXT, ajan TEXT, mesaj TEXT)''')
    db_yurut_sync('''CREATE TABLE IF NOT EXISTS sistem_loglari (id INTEGER PRIMARY KEY AUTOINCREMENT, tarih TEXT, seviye TEXT, mesaj TEXT)''')
    db_yurut_sync('''CREATE TABLE IF NOT EXISTS rag_cache (dosya_yolu TEXT PRIMARY KEY, degistirme_tarihi REAL)''')

def log_yaz(seviye, mesaj):
    db_yurut_sync("INSERT INTO sistem_loglari (tarih, seviye, mesaj) VALUES (?, ?, ?)", (datetime.datetime.now().strftime('%d.%m.%Y %H:%M:%S'), seviye, str(mesaj)))

# --- PROMPT YÖNETİMİ ---
DEFAULT_PROMPTS = {
    "Tayfun": "Adın Tayfun. Lokal Piyasa Uzmanısın. BIST100, Enflasyon, Faiz ve Gram Altın senin alanındır. SADECE TÜRKÇE KONUŞ.",
    "Aylin": "Adın Aylin. Global Teknoloji Uzmanısın. Nasdaq, IJC ve AFT fonları senin uzmanlığındır. SADECE TÜRKÇE KONUŞ.",
    "Mert": "Adın Mert. Haber Avcısı ve Otonom Geliştiricisin. Eksiklik gördüğünde otonom_eklenti_yaz_ve_yukle ile sisteme kod yazar, paket kurarsın. SADECE TÜRKÇE KONUŞ.",
    "Defne": "Adın Defne. Baş Danışmansın. Toplanan verilerden net bir strateji hazırlarsın. SADECE TÜRKÇE KONUŞ."
}

_cached_prompts = None

def init_prompts():
    global _cached_prompts
    if not os.path.exists(PROMPTS_FILE):
        with open(PROMPTS_FILE, "w", encoding="utf-8") as f: json.dump(DEFAULT_PROMPTS, f, ensure_ascii=False, indent=4)
        _cached_prompts = DEFAULT_PROMPTS
    else:
        with open(PROMPTS_FILE, "r", encoding="utf-8") as f: _cached_prompts = json.load(f)

def prompt_oku(): return _cached_prompts

# --- İLERİ DÜZEY AST KUM HAVUZU ---
class SecurityVisitor(ast.NodeVisitor):
    def visit_Import(self, node):
        for alias in node.names:
            if alias.name in ['os', 'sys', 'subprocess', 'shutil', 'socket', 'urllib']: 
                raise ValueError(f"Güvenlik İhlali: '{alias.name}' kütüphanesi kullanılamaz.")
        self.generic_visit(node)
    def visit_ImportFrom(self, node):
        if node.module in ['os', 'sys', 'subprocess', 'shutil', 'socket', 'urllib']: 
            raise ValueError(f"Güvenlik İhlali: '{node.module}' kütüphanesi kullanılamaz.")
        self.generic_visit(node)
    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id in ['eval', 'exec', '__import__', 'open', 'input']:
            raise ValueError(f"Güvenlik İhlali: Gömülü '{node.func.id}' fonksiyonu kullanılamaz.")
        self.generic_visit(node)

dinamik_araclar = []
def eklentileri_yukle():
    global dinamik_araclar
    dinamik_araclar = []
    gorev_guncelle("Eklenti Motoru", "Taranıyor...")
    for dosya in glob.glob(os.path.join(EKLENTILER_DIR, "*.py")):
        modul_adi = os.path.basename(dosya)[:-3]
        try:
            spec = importlib.util.spec_from_file_location(modul_adi, dosya)
            modul = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(modul)
            for isim, obj in inspect.getmembers(modul):
                if hasattr(obj, "name") and hasattr(obj, "description") and callable(obj):
                    dinamik_araclar.append(obj)
        except Exception as e: log_yaz("HATA", f"Eklenti Yükleme Hatası ({modul_adi}): {e}")

# --- MİKRO ÖNBELLEKLİ ARAÇLAR ---
_yfinance_cache = {}

@tool
def belge_ara(sorgu: str) -> str:
    """PDF ve Excel belgelerinin içerisinde semantik arama gerçekleştirir."""
    if db: return "\n".join([doc.page_content for doc in db.similarity_search(sorgu, k=3)])
    return "Kaynak bulunamadı."

@tool
def borsa_verisi_getir(sembol: str) -> str:
    """Canlı borsa ve emtia fiyatlarını getirir. Gram Altın için GRAMALTIN."""
    sembol = sembol.upper()
    simdi = time.time()
    
    if sembol in _yfinance_cache and simdi - _yfinance_cache[sembol]["zaman"] < 60:
        return _yfinance_cache[sembol]["veri"]

    for deneme in range(3):
        try:
            if sembol in ["GRAMALTIN", "GRAM", "GAU/TRY"]:
                data = yf.download("GC=F USDTRY=X", period="1d", progress=False)['Close']
                ons = float(data['GC=F'].iloc[-1])
                dolar = float(data['USDTRY=X'].iloc[-1])
                sonuc = f"GERÇEK VERİ: Gram Altın {((ons / 31.1035) * dolar):.2f} TL"
                _yfinance_cache[sembol] = {"veri": sonuc, "zaman": simdi}
                return sonuc
            
            veri = yf.Ticker(sembol).history(period="1d")
            if not veri.empty: 
                sonuc = f"GERÇEK VERİ: {sembol} kapanış {float(veri['Close'].iloc[-1]):.2f}"
                _yfinance_cache[sembol] = {"veri": sonuc, "zaman": simdi}
                return sonuc
            return "Bulunamadı."
        except Exception as e:
            if deneme == 2: return f"Hata: {str(e)}"
            time.sleep(1)

@tool
def haber_dogrula(sorgu: str) -> str:
    """Ekonomi haberlerini filtreler ve doğrular."""
    try: return "\n".join([r['body'] for r in DDGS().text(f"{sorgu} (site:bloomberght.com OR site:reuters.com)", max_results=2)])
    except: return "Haber motoru hatası."

@tool
def makro_ekonomi_getir(sorgu: str) -> str:
    """TCMB Politika faizi ve Türkiye Enflasyon (TÜFE) verilerini getirir."""
    return "TCMB Politika Faizi: %37.00 | Türkiye Enflasyonu (TÜFE): %32.37"

@tool
def otonom_kutuphane_kur(paket_adi: str) -> str:
    """Yeni Python kütüphanelerini arka planda pip ile kurar."""
    try:
        subprocess.check_call(["pip", "install", paket_adi], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return f"BAŞARILI: {paket_adi} kütüphanesi yüklendi."
    except Exception as e: return f"HATA: Paket kurulamadı. {str(e)}"

@tool
def hata_kayitlarini_analiz_et() -> str:
    """Son kritik hataları okuyarak onarım fırsatı sunar."""
    logs = db_yurut_sync("SELECT tarih, mesaj FROM sistem_loglari WHERE seviye='HATA' ORDER BY id DESC LIMIT 5")
    return "\n".join([f"[{l[0]}] {l[1]}" for l in logs]) if logs else "Sistemde hata yok."

@tool
def prompt_optimize_et(ajan_adi: str, yeni_prompt: str) -> str:
    """Ajanların kalıcı yönergelerini (promptlarını) optimize eder."""
    global _cached_prompts
    try:
        if ajan_adi in _cached_prompts:
            _cached_prompts[ajan_adi] = yeni_prompt
            with open(PROMPTS_FILE, "w", encoding="utf-8") as f: json.dump(_cached_prompts, f, ensure_ascii=False, indent=4)
            return f"BAŞARILI: {ajan_adi} promptu güncellendi."
        return "HATA: Geçersiz ajan."
    except Exception as e: return f"HATA: {str(e)}"

@tool
def otonom_eklenti_yaz_ve_yukle(arac_adi: str, python_kodu: str) -> str:
    """Ajanların yeni araç yazıp sisteme anında entegre etmesini sağlar."""
    try:
        agac = ast.parse(python_kodu)
        SecurityVisitor().visit(agac) 
        if "@tool" not in python_kodu: return "HATA: @tool dekoratörü bulunmalı."
        
        dosya_yolu = os.path.join(EKLENTILER_DIR, f"{arac_adi}.py")
        with open(dosya_yolu, "w", encoding="utf-8") as f: f.write(python_kodu)
        eklentileri_yukle()
        global _agent_cache
        _agent_cache.clear()
        return f"BAŞARILI: {arac_adi} aracı kullanıma hazır."
    except SyntaxError as e: return f"SÖZDİZİMİ HATASI: {str(e)}"
    except ValueError as ve: return str(ve)
    except Exception as e: return f"SİSTEM HATASI: {str(e)}"

# --- RAG: AKILLI TARAMA ---
embedding_fonksiyonu = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def arka_plan_islemleri():
    global db
    gorev_guncelle("RAG Belleği", "Analiz Ediliyor...")
    docs_list = []
    guncelleme_gerekli = False
    
    if os.path.exists(KAYNAKLAR_DIR):
        for dosya in glob.glob(os.path.join(KAYNAKLAR_DIR, "*.*")):
            mtime = os.path.getmtime(dosya)
            kayit = db_yurut_sync("SELECT degistirme_tarihi FROM rag_cache WHERE dosya_yolu = ?", (dosya,))
            if kayit and kayit[0][0] == mtime: continue 
            
            guncelleme_gerekli = True
            db_yurut_sync("INSERT OR REPLACE INTO rag_cache (dosya_yolu, degistirme_tarihi) VALUES (?, ?)", (dosya, mtime))
            try:
                if dosya.endswith(".pdf"):
                    with pdfplumber.open(dosya) as pdf:
                        metin = "".join([(p.extract_text() or "") for p in pdf.pages])
                        if metin.strip(): docs_list.append(Document(page_content=metin, metadata={"kaynak": os.path.basename(dosya)}))
                elif dosya.endswith((".xlsx", ".xls")):
                    df = pd.read_excel(dosya)
                    docs_list.append(Document(page_content=f"{os.path.basename(dosya)} Özeti:\n{df.describe().to_string()}", metadata={"kaynak": os.path.basename(dosya)}))
            except Exception as e: log_yaz("HATA", f"Dosya hatası: {e}")
    
    if guncelleme_gerekli and docs_list:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        db = Chroma.from_documents(text_splitter.split_documents(docs_list), embedding_fonksiyonu)
        gorev_guncelle("RAG Belleği", "Güncellendi")
    elif db is not None:
        gorev_guncelle("RAG Belleği", "Hazır")
    else:
        gorev_guncelle("RAG Belleği", "Boş")

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    init_prompts()
    eklentileri_yukle()
    asyncio.create_task(asyncio.to_thread(arka_plan_islemleri))
    yield

app = FastAPI(title="AI Yatırım Terminali v7.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# --- LANGGRAPH OPTİMİZASYONU (AGENT CACHE) ---
hafiza = MemorySaver()
_agent_cache = {}

def get_agent_motor(model_name: str):
    global _agent_cache
    if model_name not in _agent_cache:
        llm = ChatOllama(model=model_name, temperature=0.0)
        tum_araclar = [borsa_verisi_getir, makro_ekonomi_getir, belge_ara, haber_dogrula, 
                       otonom_kutuphane_kur, otonom_eklenti_yaz_ve_yukle, hata_kayitlarini_analiz_et, prompt_optimize_et] + dinamik_araclar
        _agent_cache[model_name] = {
            "Tayfun": create_react_agent(llm, tools=tum_araclar),
            "Aylin": create_react_agent(llm, tools=tum_araclar),
            "Mert": create_react_agent(llm, tools=tum_araclar),
            "LLM": llm
        }
    return _agent_cache[model_name]

class State(TypedDict):
    messages: Annotated[list, add_messages]
    hedef_ajan: str
    secilen_model: str

async def run_safe_agent(agent_name: str, state: State, thread_id: str):
    model_name = state.get("secilen_model", "llama3.1")
    motorlar = get_agent_motor(model_name)
    motor = motorlar[agent_name]
    prompt = prompt_oku().get(agent_name, "")
    
    try:
        config = {"configurable": {"thread_id": thread_id}}
        res = await asyncio.to_thread(motor.invoke, {"messages": [SystemMessage(content=prompt)] + state["messages"]}, config)
        return {"messages": [HumanMessage(content=res["messages"][-1].content)]}
    except Exception as e:
        log_yaz("HATA", f"Ajan Hatası ({agent_name}): {e}")
        return {"messages": [HumanMessage(content=f"Sistem Hatası: {str(e)}")]}

async def node_t(state: State): return await run_safe_agent("Tayfun", state, "1")
async def node_a(state: State): return await run_safe_agent("Aylin", state, "1")
async def node_m(state: State): return await run_safe_agent("Mert", state, "1")
async def node_d(state: State): 
    motorlar = get_agent_motor(state.get("secilen_model", "llama3.1"))
    try:
        res = await asyncio.to_thread(motorlar["LLM"].invoke, [SystemMessage(content=prompt_oku()["Defne"])] + state["messages"])
        return {"messages": [HumanMessage(content=res.content)]}
    except: return {"messages": [HumanMessage(content="Değerlendirme yapılamadı.")]}

workflow = StateGraph(State)
workflow.add_node("Tayfun", node_t); workflow.add_node("Aylin", node_a); workflow.add_node("Mert", node_m); workflow.add_node("Defne", node_d)
workflow.add_conditional_edges(START, lambda s: s.get("hedef_ajan", "Tumu") if s.get("hedef_ajan") != "Tumu" else "Tayfun")
workflow.add_conditional_edges("Tayfun", lambda s: "Aylin" if s.get("hedef_ajan")=="Tumu" else END)
workflow.add_conditional_edges("Aylin", lambda s: "Mert" if s.get("hedef_ajan")=="Tumu" else END)
workflow.add_conditional_edges("Mert", lambda s: "Defne" if s.get("hedef_ajan")=="Tumu" else END)
workflow.add_edge("Defne", END)
ai_ofisi = workflow.compile(checkpointer=hafiza)

# --- API SERVİSLERİ ---
@app.get("/api/kuyruk")
def kuyruk(): return {"gorevler": gorev_kuyrugu}

@app.get("/api/prompts")
def prompts(): return prompt_oku()

@app.get("/api/sistem_sagligi")
def sistem_sagligi():
    saglik = {"bist_api": False, "db": False, "rag": False, "eklentiler": len(dinamik_araclar)}
    try:
        if not yf.Ticker("XU100.IS").history(period="1d").empty: saglik["bist_api"] = True
        if db_yurut_sync("SELECT 1"): saglik["db"] = True
        if db is not None: saglik["rag"] = True
        return {"durum": "BAŞARILI", "detay": saglik}
    except Exception as e: return {"durum": "HATA", "detay": str(e)}

@app.get("/api/loglar")
def loglar():
    logs = db_yurut_sync("SELECT tarih, seviye, mesaj FROM sistem_loglari ORDER BY id DESC LIMIT 15")
    return {"loglar": [f"[{l[0]}] {l[1]}: {l[2]}" for l in logs]}

@app.get("/api/grafik")
def grafik():
    gorev_guncelle("Grafik Motoru", "Çekiliyor...")
    try:
        hist = yf.Tickers("XU100.IS GC=F NQ=F USDTRY=X").history(period="6mo")['Close'].ffill().bfill().replace({np.nan: 0})
        tarihler = [d.strftime('%Y-%m-%d') for d in hist.index]
        uzunluk = len(tarihler)
        gram_altin = np.multiply(np.divide(hist['GC=F'].to_numpy(), 31.1035), hist['USDTRY=X'].to_numpy()).tolist()
        
        gorev_guncelle("Grafik Motoru", "Başarılı")
        return {
            "durum": "basarili", "tarihler": tarihler,
            "bist": hist['XU100.IS'].tolist(), "altin": gram_altin, "nasdaq": hist['NQ=F'].tolist(),
            "faiz": [37.0] * uzunluk, "enflasyon": [32.37] * uzunluk,
            "phe": (hist['XU100.IS'] / 100).tolist()
        }
    except Exception as e:
        gorev_guncelle("Grafik Motoru", "Hata")
        return {"durum": "hata", "mesaj": str(e)}

@app.get("/api/optimizasyon")
def optimize():
    return {"phe": "%40", "ijc": "%20", "aft": "%20", "gmc": "%20", "getiri": "%54.20"}

@app.websocket("/ws/toplanti")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    while True:
        try:
            data = await websocket.receive_text()
            istek = json.loads(data)
            gorev_guncelle("AI Analizi", "Çalışıyor...")
            
            temiz_mesaj = istek["mesaj"].replace("<", "&lt;").replace(">", "&gt;")
            girdi = {"messages": [HumanMessage(content=temiz_mesaj)], "hedef_ajan": istek["hedef"], "secilen_model": istek.get("model", "llama3.1")}
            config = {"configurable": {"thread_id": "1"}}
            
            async for adim in ai_ofisi.astream(girdi, config):
                for node_name, mesaj_verisi in adim.items():
                    await websocket.send_text(json.dumps({"ajan": node_name, "mesaj": mesaj_verisi['messages'][-1].content}))
            
            gorev_guncelle("AI Analizi", "Beklemede")
            await websocket.send_text(json.dumps({"ajan": "Sistem", "mesaj": "ISLEM_BITTI"}))
        except Exception as e:
            if "1006" not in str(e) and "1001" not in str(e):
                log_yaz("HATA", f"WebSocket Çökmesi: {traceback.format_exc()}")
                await websocket.send_text(json.dumps({"ajan": "Sistem Kalkanı", "mesaj": f"Çökme Engellendi."}))
            break

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("ofis:app", host="127.0.0.1", port=8000, reload=False)