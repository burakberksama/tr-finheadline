"""Uçtan uca: başlık → finans dışı filtresi → duygu (nötr eşikli).

    from finsent.pipeline import Pipeline
    Pipeline().run(["Borsa güne düşüşle başladı"])
"""
import pandas as pd

from finsent.config import LABELS, MODELS_DIR
from finsent.models.calibrate import DEFAULT_MARGIN, apply_margin
from finsent.models.offtopic import Embedder, load as load_offtopic
from finsent.models.transformer import Predictor


class Pipeline:
    #: Yayına alınan model: kıyaslama verisiyle eğitilip LLM etiketli gerçek haber
    #: başlıklarıyla ikinci aşamada ince ayar yapılmış XLM-RoBERTa.
    #:
    #: Neden BERTurk damıtması değil? Türkçe gerçek başlıklarda BERTurk damıtması biraz
    #: daha iyi (0,712 vs 0,684) ama İngilizceyi kaybediyor (kıyaslama EN 0,508 vs 0,819).
    #: Tek modelle iki dili tutmanın bedeli Türkçede 0,028; tersi İngilizcede 0,31.
    #: Yalnızca Türkçe gerekiyorsa: FINSENT_MODEL=models/berturk-damitma-ikinci-asama-s42
    #:
    #: Nötr eşiği uygulanmaz. Bu modelde eşik tohuma göre savruluyor: en iyi eşik
    #: tohum 42'de 0,76, tohum 2'de 0,48; sabit 0,80 eşiği tohum 2'yi 0,690'dan 0,434'e
    #: düşürüyor. Ham tahmin ise kararlı (0,6840 ± 0,0088, 3 tohum).
    DEFAULT_MODEL = MODELS_DIR / "berturk-damitma-ikinci-asama-xlmr-s42"

    def __init__(self, sentiment_path=None, margin=None,
                 offtopic_threshold: float = 0.5, device=None):
        sentiment_path = sentiment_path or self.DEFAULT_MODEL
        self.sentiment = Predictor(str(sentiment_path), device=device)
        self.embedder = Embedder(device=device)
        self.offtopic = load_offtopic()
        self.margin = margin
        self.offtopic_threshold = offtopic_threshold

    def run(self, texts: list[str]) -> pd.DataFrame:
        """Sütunlar: text, is_offtopic, offtopic_prob, label, raw_label, confidence.

        Finans dışı başlıklara duygu etiketi verilmez (label = None).
        """
        if not texts:
            return pd.DataFrame(columns=["text", "is_offtopic", "offtopic_prob", "label",
                                         "raw_label", "confidence"])
        off_i = list(self.offtopic.classes_).index("offtopic")
        off_p = self.offtopic.predict_proba(self.embedder(texts))[:, off_i]
        is_off = off_p >= self.offtopic_threshold

        df = pd.DataFrame({"text": texts, "is_offtopic": is_off, "offtopic_prob": off_p.round(4)})
        df[["label", "raw_label", "confidence"]] = None
        keep = ~is_off
        if keep.any():
            probs = self.sentiment.predict_proba([t for t, k in zip(texts, keep) if k])
            df.loc[keep, "label"] = (apply_margin(probs, self.margin) if self.margin
                                     else [LABELS[int(i)] for i in probs.argmax(-1)])
            df.loc[keep, "raw_label"] = [LABELS[int(i)] for i in probs.argmax(-1)]
            df.loc[keep, "confidence"] = probs.max(-1).round(4)
        df["confidence"] = pd.to_numeric(df.confidence)  # None'lı atama object bırakıyor
        return df
