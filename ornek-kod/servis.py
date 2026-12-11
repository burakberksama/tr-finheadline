"""TR-FinHeadline çıkarım servisi — Hugging Face Space.

Yayına alınan iki kademeli sistem (bkz. docs/rapor.html, Şekil 1):

  1. konu-dışı süzgeci — xlm-roberta-base ortalama havuzlanmış gömme + lojistik
     regresyon (5-kat çapraz doğrulama makro-F1 0,82)
  2. duygu sınıflandırıcı — kıyaslama verisiyle eğitilip LLM etiketli gerçek haber
     başlıklarıyla ikinci aşamada ince ayar yapılmış XLM-R
     (gerçek TR başlıklar 0,684 ± 0,009 · İngilizce 0,819 ± 0,011)

Ağırlıklar **özel** bir Hub deposundadır; Space onları `HF_TOKEN` gizli değişkeniyle
indirir. Çıkarım tamamen çevrimdışıdır: hiçbir aşamada büyük dil modeli çağrılmaz.

Uçlar
  GET  /health   → model yüklü mü, hangi depo
  POST /predict  → {"texts": [...]} → başlık başına bir sonuç
  GET  /         → Gradio arayüzü (insanlar için)

Gizli değişkenler (Space → Settings → Variables and secrets)
  HF_TOKEN          zorunlu — özel model deposunu okuyabilen belirteç
  FINSENT_MODEL_REPO  zorunlu — ör. "kullanici/tr-finheadline-xlmr"
  FINSENT_API_KEY   isteğe bağlı — doluysa /predict `X-API-Key` başlığı ister
"""
import os
import threading

import gradio as gr
import joblib
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["negative", "neutral", "positive"]

#: Konu-dışı gömmesini üreten gövde, model deposundaki alt klasör. Stok
#: `xlm-roberta-base` **değildir**: projenin kendi ince ayarlı XLM-R'ının gövdesidir ve
#: lojistik regresyon onun gömmeleriyle eğitilmiştir. Stok modelle süzgeç çalışmaz —
#: ilk kurulumda tam da bu oldu, spor başlığı konu-dışı sayılmadı (0,50 vs 0,9998).
ENCODER_SUBDIR = "offtopic_encoder"

#: Kanarya: süzgeç doğru gövdeyle çalışıyorsa bu başlık açık ara konu-dışı çıkar.
#: Yanlış kodlayıcıda olasılık 0,5 civarına düşer, ki bu sessizce yanlış çalışmaktır.
CANARY_TEXT = "Takımın yeni transferi açıklandı"
CANARY_MIN = 0.9
MODEL_REPO = os.environ.get("FINSENT_MODEL_REPO", "")
API_KEY = os.environ.get("FINSENT_API_KEY", "")
OFFTOPIC_THRESHOLD = 0.5

MAX_TEXTS = 25                        # tek istekte en çok başlık
MAX_CHARS = 300                       # başlık başına en çok karakter

_lock = threading.Lock()
_state: dict = {}
_errors: list[str] = []


class NotReady(Exception):
    """Model yüklenemedi. Mesajı kullanıcıya gösterilecek kadar açık olmalı."""


def _load() -> dict:
    """Modelleri bir kez yükler. Space uykudan kalkınca ilk istek bunu tetikler."""
    if _state:
        return _state
    with _lock:
        if _state:
            return _state
        if not MODEL_REPO:
            raise NotReady("FINSENT_MODEL_REPO tanımlı değil")

        try:
            path = snapshot_download(repo_id=MODEL_REPO, token=os.environ.get("HF_TOKEN"))
        except Exception as e:
            # En sık neden: HF_TOKEN yok ya da özel depoyu okuyamıyor. Çıplak 500
            # yerine nedeni söyle; yoksa kurulum hatası yığın izinde kaybolur.
            reason = ("HF_TOKEN eksik ya da bu depoyu okuyamıyor"
                      if "401" in str(e) or "Repository Not Found" in str(e)
                      else type(e).__name__)
            _errors.append(reason)
            raise NotReady(f"{MODEL_REPO} indirilemedi: {reason}") from e

        _state["tok"] = AutoTokenizer.from_pretrained(path)
        _state["clf"] = AutoModelForSequenceClassification.from_pretrained(path).eval()
        enc_path = os.path.join(path, ENCODER_SUBDIR)
        if not os.path.isdir(enc_path):
            raise NotReady(f"{MODEL_REPO} içinde {ENCODER_SUBDIR}/ yok: konu-dışı "
                           "süzgeci doğru gövde olmadan çalışmaz")
        _state["enc_tok"] = AutoTokenizer.from_pretrained(enc_path)
        _state["enc"] = AutoModel.from_pretrained(enc_path).eval()
        _state["offtopic"] = joblib.load(os.path.join(path, "offtopic_lr.joblib"))
        _state["off_i"] = list(_state["offtopic"].classes_).index("offtopic")
    return _state


@torch.no_grad()
def _embed(texts: list[str]) -> np.ndarray:
    """Ortalama havuzlanmış cümle gömmesi — eğitimdeki ile birebir aynı işlem."""
    s = _load()
    out = []
    for i in range(0, len(texts), 32):
        enc = s["enc_tok"](texts[i:i + 32], padding=True, truncation=True,
                           max_length=64, return_tensors="pt")
        h = s["enc"](**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).numpy())
    return np.vstack(out)


@torch.no_grad()
def _sentiment(texts: list[str]) -> np.ndarray:
    s = _load()
    probs = []
    for i in range(0, len(texts), 32):
        enc = s["tok"](texts[i:i + 32], padding=True, truncation=True,
                       max_length=128, return_tensors="pt")
        probs.append(s["clf"](**enc).logits.softmax(-1).numpy())
    return np.concatenate(probs)


def score(texts: list[str]) -> list[dict]:
    """Başlık listesi → başlık başına {text, offtopic, offtopic_prob, label, confidence}.

    Konu dışı bulunan başlıklara duygu etiketi verilmez: duygu modeli yalnızca finans
    başlıklarıyla eğitildiği için spor ya da magazin başlığına verdiği etiket anlamsızdır.
    """
    texts = [t.strip()[:MAX_CHARS] for t in texts if t and t.strip()]
    if not texts:
        return []

    off_p = _load()["offtopic"].predict_proba(_embed(texts))[:, _load()["off_i"]]
    rows = [{"text": t, "offtopic": bool(p >= OFFTOPIC_THRESHOLD),
             "offtopic_prob": round(float(p), 4), "label": None, "confidence": None}
            for t, p in zip(texts, off_p)]

    keep = [i for i, r in enumerate(rows) if not r["offtopic"]]
    if keep:
        probs = _sentiment([rows[i]["text"] for i in keep])
        for i, p in zip(keep, probs):
            rows[i]["label"] = LABELS[int(p.argmax())]
            rows[i]["confidence"] = round(float(p.max()), 4)
    return rows


# --------------------------------------------------------------------------- API

api = FastAPI(title="TR-FinHeadline", docs_url=None, redoc_url=None)


class PredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_TEXTS)


def _canary() -> float | None:
    """Süzgeç beklendiği gibi mi? Yalnızca model yüklüyse, bir kez hesaplanır."""
    if not _state:
        return None
    if "canary" not in _state:
        _state["canary"] = float(score([CANARY_TEXT])[0]["offtopic_prob"])
    return _state["canary"]


@api.get("/health")
def health():
    canary = _canary()
    return {"ok": not _errors and (canary is None or canary >= CANARY_MIN),
            "loaded": bool(_state), "repo": MODEL_REPO,
            "error": _errors[-1] if _errors else None,
            "key_required": bool(API_KEY),
            "canary": None if canary is None else round(canary, 4)}


@api.post("/warm")
def warm():
    """Modeli uyandırır. Sayfa açılırken çağrılır ki kullanıcı yazarken hazır olsun."""
    try:
        _load()
    except NotReady as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return {"ok": True}


@api.post("/predict")
def predict(req: PredictRequest, x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="anahtar geçersiz")
    try:
        return {"results": score(req.texts)}
    except NotReady as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


# ------------------------------------------------------------------------ Gradio

DESCRIPTION = """
Türkçe ve İngilizce finans haber başlıklarını sınıflandırır. Başlık önce konu-dışı
süzgecinden geçer; finansla ilgili bulunanlara **pozitif / negatif / nötr** etiketi verilir.

Gerçek haber akışında makro-F1 0,684 (Türkçe) · 0,819 (İngilizce).
**Yatırım tavsiyesi değildir.**
"""


def _ui(text: str):
    rows = score(text.splitlines())
    return [[r["text"],
             "konu dışı" if r["offtopic"] else r["label"],
             "—" if r["offtopic"] else f"{r['confidence']:.2f}"] for r in rows]


demo = gr.Interface(
    fn=_ui,
    inputs=gr.Textbox(lines=6, label="Başlıklar (her satır bir başlık)",
                      placeholder="Borsa güne düşüşle başladı"),
    outputs=gr.Dataframe(headers=["Başlık", "Etiket", "Güven"], wrap=True),
    title="TR-FinHeadline",
    description=DESCRIPTION,
    allow_flagging="never",
)

app = gr.mount_gradio_app(api, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
