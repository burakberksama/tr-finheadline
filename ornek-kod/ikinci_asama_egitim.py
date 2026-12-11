"""Damıtma deneyi: LLM etiketli gerçek haber başlıklarıyla eğitim.

Soru: Kıyaslama verisi gerçek haber akışına transfer olmuyorsa, aynı akıştan
toplanıp LLM ile etiketlenmiş başlıklar daha iyi bir eğitim sinyali verir mi?

İki kol:
  --kol ikinci-asama  kıyaslamada eğitilmiş BERTurk'ü LLM etiketleriyle sürdür
  --kol sifirdan      ham BERTurk'ü yalnızca LLM etiketleriyle eğit (kontrol)

Eğitim verisi `data/labeled/tr_llm.csv`; altın standartla kesişimi sıfırdır
(scripts/run_damitma.py --kontrol ile doğrulanabilir).

  python scripts/run_damitma.py --kol ikinci-asama --epochs 3 --lr 1e-5
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finsent.config import LABELED_DIR, LABELS, MODELS_DIR          # noqa: E402
from finsent.evaluate import benchmark_test, evaluate_model, real_test, save, table  # noqa: E402
from finsent.models.transformer import train                        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kol", choices=["ikinci-asama", "sifirdan", "ikinci-asama-xlmr"],
                default="ikinci-asama")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--n", type=int, default=0, help="eğitimde kullanılacak satır sayısı (0 = hepsi)")
ap.add_argument("--kontrol", action="store_true", help="yalnızca sızıntı kontrolü yap, çık")
args = ap.parse_args()

df = pd.read_csv(LABELED_DIR / "tr_llm.csv")
df = df[df.label.isin(LABELS)].drop_duplicates("text").reset_index(drop=True)

gold, bench = real_test(), benchmark_test()
leak_gold = len(set(df.text) & set(gold.text))
leak_bench = len(set(df.text) & set(bench.text))
print(f"eğitim: {len(df)} LLM etiketli gerçek başlık | sızıntı — altın standart: "
      f"{leak_gold}, kıyaslama testi: {leak_bench}")
assert leak_gold == 0 and leak_bench == 0, "SIZINTI: eğitim verisi test kümesiyle kesişiyor"
if args.kontrol:
    sys.exit(0)

va = df.groupby("label", group_keys=False).sample(frac=0.15, random_state=args.seed)
tr = df.drop(va.index)
if args.n:
    # Doyum eğrisi: sınıf oranlarını koruyarak alt örnekle. Doğrulama kümesi sabit
    # kalır ki koşular aynı ölçütle karşılaştırılabilsin.
    frac = min(1.0, args.n / len(tr))
    tr = tr.groupby("label", group_keys=False).sample(frac=frac, random_state=args.seed)
tr = tr.reset_index(drop=True)
va = va.reset_index(drop=True)
print(f"eğitim {len(tr)} | doğrulama {len(va)} | sınıflar {tr.label.value_counts().to_dict()}")

# ikinci-asama       : kıyaslamada eğitilmiş BERTurk'ten devam (Türkçeye uzmanlaşır)
# ikinci-asama-xlmr  : kıyaslamada eğitilmiş XLM-R'den devam (İngilizceyi korumayı dener)
# sifirdan           : ham BERTurk (kontrol kolu)
taban = {
    "ikinci-asama": str(MODELS_DIR / "berturk-s42"),
    "ikinci-asama-xlmr": str(MODELS_DIR / "xlm-roberta-base"),
    "sifirdan": "dbmdz/bert-base-turkish-cased",
}[args.kol]
out = MODELS_DIR / (f"berturk-damitma-{args.kol}" + (f"-n{len(tr)}" if args.n else "") + f"-s{args.seed}")
train(tr, va, bench, model_name=taban, out=out, epochs=args.epochs, lr=args.lr,
      seed=args.seed, gradual_unfreeze=(args.kol == "sifirdan"), report=False)

from finsent.models.transformer import Predictor                    # noqa: E402
row = evaluate_model(Predictor(str(out)), f"berturk damıtma ({args.kol})" + (f" n={len(tr)}" if args.n else "")
                     + ("" if args.seed == 42 else f" [s{args.seed}]"))
save([row])
print("\nkıyaslama:", row["benchmark"]["macro_f1"], "| gerçek:", row["real"]["macro_f1"],
      "| gerçek eşikli:", row["real_calibrated"]["macro_f1"])
print("sınıf F1 (gerçek):", row["real"]["per_class"])
pd.set_option("display.width", 200)
print("\n" + table().to_string(index=False))
