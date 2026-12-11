"""Finans dışı başlık filtresi (ikili: finance / offtopic).

Pipeline'ın ilk kademesi: duygu modeli sağlık, magazin, spor haberlerine de etiket
atıyor, bu yüzden önce konu dışı başlıkları ayıklamak gerekiyor.

Yöntem: XLM-R gövdesinden ortalama havuzlanmış gömme + lojistik regresyon.
46 offtopic örneğiyle TF-IDF yetersiz kaldı (çapraz doğrulama macro-F1 0.69,
offtopic recall 0.43); gömme aynı veride 0.82 / 0.78 veriyor — gömmeler önceden
eğitilmiş dil bilgisini taşıdığı için az örnekle öğreniyor.
"""
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer

from finsent.config import LABELED_DIR, MODELS_DIR

MODEL_PATH = MODELS_DIR / "offtopic_lr.joblib"
ENCODER_PATH = MODELS_DIR / "xlm-roberta-base"


class Embedder:
    """Ortalama havuzlanmış cümle gömmesi. Duygu modeliyle aynı gövdeyi paylaşır."""

    def __init__(self, path=ENCODER_PATH, device=None):
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModel.from_pretrained(str(path)).eval()
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model.to(self.device)

    @torch.no_grad()
    def __call__(self, texts, bs: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(list(texts[i:i + bs]), padding=True, truncation=True,
                           max_length=64, return_tensors="pt").to(self.device)
            h = self.model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        return np.vstack(out)


def load_labels(include_llm: bool = True) -> pd.DataFrame:
    """Etiketli başlıklar. `labeler` sütunu: human (araştırmacı) / llm.

    İnsan etiketleri hem eski elle etiketlenen kümeden hem de etiketleme aracının
    dışa aktarımından (`site_export.csv`, yalnızca `arastirmaci` rolü) gelir.
    """
    parts = [pd.read_csv(LABELED_DIR / "tr_rss.csv").assign(labeler="human")]
    site = LABELED_DIR / "site_export.csv"
    if site.exists():
        s = pd.read_csv(site)
        s = s[(s.labeler_role == "arastirmaci") & (s.label != "uncertain")]
        parts.append(s[["text", "label"]].assign(labeler="human"))
    llm = LABELED_DIR / "tr_llm.csv"
    if include_llm and llm.exists():
        parts.append(pd.read_csv(llm))
    d = pd.concat(parts, ignore_index=True).drop_duplicates("text")
    d["y"] = np.where(d.label == "offtopic", "offtopic", "finance")
    return d[["text", "y", "labeler"]].reset_index(drop=True)


def train(save: bool = True, embedder: Embedder | None = None, human: bool = True):
    """human=False → sadece llm etiketleriyle eğit.

    Yayına alınan süzgeç `human=True` ile eğitilir: LLM etiketleri konu-dışı sınıfını
    sistematik olarak az gösteriyor (Gemini %10,5–21,1 · insan %32,1), bu yanlılık
    doğrudan süzgece geçiyor. Bu nedenle süzgecin raporlanan başarımı tutulan bir test
    kümesinden değil, 5-kat çapraz doğrulamadan gelir (bkz. `docs/makale_iskeleti.md`
    Tablo 4); duygu modelinin altın standardı bundan etkilenmez, farklı bir görevdir.
    """
    d = load_labels()
    if not human:
        d = d[d.labeler == "llm"]
    emb = embedder or Embedder()
    X = emb(d.text.tolist())
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(X, d.y)
    if save:
        joblib.dump(clf, MODEL_PATH)
    return clf


def load() -> LogisticRegression:
    return joblib.load(MODEL_PATH)
