# TR-FinHeadline

**Türkçe finansal haber başlıkları için insan etiketli bir değerlendirme kümesi, alan
kaymasının ölçümü ve LLM damıtmasıyla kapatılması.**

Kıyaslama test setlerinde iyi görünen modeller gerçek haber akışında ne kadar kaybediyor,
bu kayıp nereden geliyor ve kapatılabiliyor mu? Bu depo, o soruyu yanıtlayan çalışmanın
vitrinidir: temsilî kod parçaları, örnek başlıklar ve ölçülen sonuçlar.

🔗 **Çalışan araç:** <https://burakberksama.com/finans-duygu-analizi>
📄 **Ayrıntılı anlatım:** <https://burakberksama.com/projeler/finansal-duygu-analizi>

---

## Soru

Türkçe finansal duygu analizi için kamuya açık, insan etiketli ve etiketleme protokolü
belgelenmiş bir haber başlığı veri seti literatürde bulunamadı. Mevcut çalışmalar ya
sözlük tabanlı, ya KAP açıklamaları gibi kurumsal metinleri kullanıyor, ya da çevrilmiş
İngilizce kaynaklara dayanıyor.

Asıl boşluk veri eksikliğinden biraz daha derinde: modeller kıyaslama setlerinin kendi
test bölümlerinde yüksek başarım raporluyor, ama bu başarımın gerçek haber akışında
korunup korunmadığı ölçülmüyor.

## Veri seti

Dokuz canlı Türkçe haber akışından (RSS) ve Newsdata.io'dan yedi hafta boyunca başlık
toplandı; **605'i elle etiketlendi**.

- **Sınıflar** — pozitif, negatif, nötr, konu-dışı; etiketleyici kararsız kaldığında *belirsiz*
- **Protokol** — yazılı etiketleme kılavuzu, 25 başlıklık kalibrasyon turu, ardından bağımsız etiketleme
- **Araç** — bu iş için yazılan ayrı bir etiketleme arayüzü (Laravel + Filament): anahtarla giriş, tek ekranda tek başlık, süre ölçümü, örtüşme yönetimi
- **Etiketleyiciler** — araştırmacı (488 başlık), iki büyük dil modeli (488'er), iki finans profesyoneli (100'er örtüşme etiketi)
- **Referans etiketler** yalnızca insan etiketlerinden kuruldu; LLM etiketleri ölçülen taraf, oy veren taraf değil

`ornek-veri/` altında her sınıftan 15'er başlıklık bir örnek var. Tam veri seti kalıcı
bir arşive DOI ile yüklenecek.

## Bulgu 1 — Kayıp mimariden bağımsız

Her model iki ayrı kümede ölçüldü: eğitim verisiyle aynı dağılımdan gelen kıyaslama test
seti (2.121 cümle) ve gerçek haber akışı (411 başlık). Birincil metrik makro-F1.

| Model | Kıyaslama | Gerçek akış | Fark |
|---|---|---|---|
| XLM-RoBERTa | 0,792 | 0,497 | −0,295 |
| TF-IDF + lojistik regresyon | 0,725 | 0,467 | −0,258 |
| BERTurk (3 tohum) | 0,749 | 0,542 | −0,207 |
| Claude Opus 5 — sıfır-atış | — | 0,786 | — |
| Gemini 3.5 Flash-Lite — sıfır-atış | — | 0,748 | — |

![Alan kayması](gorseller/alan-kaymasi.png)

Tablonun iki yarısı birlikte okunduğunda sonuç net. Kayıp üç ayrı mimaride de var, yani
model seçimiyle ilgili değil. Hiç eğitim verisi görmemiş dil modelleri aynı başlıklarda
0,75–0,79 alıyor, yani görev de öğrenilemez değil. **Sorun eğitim verisinin alanında.**

Kaybın neredeyse tamamı nötr sınıfının çöküşünden geliyor: geri çağırma 0,78'den 0,22'ye
düşüyor ve nötr başlıkların yarıdan fazlası negatif okunuyor.

## Bulgu 2 — Kapatma: sıralı damıtma

Aynı haber akışından toplanan 524 başlık bir büyük dil modeliyle etiketlendi ve kıyaslama
verisiyle eğitilmiş modele **ikinci aşama** olarak verildi.

| Eğitim verisi | Kıyaslama | Gerçek akış |
|---|---|---|
| Yalnız kıyaslama verisi | 0,749 | 0,542 |
| Yalnız LLM etiketi (kontrol) | 0,300 | 0,504 |
| Kıyaslama → LLM etiketi | 0,702 | **0,712 ± 0,009** |

Belirleyici olan sıra. LLM etiketiyle sıfırdan eğitmek yetmiyor (0,504); önce kıyaslama
verisiyle genel dili, sonra gerçek akışla alanı öğrenmek kaybın büyük bölümünü kapatıyor —
elli saniyelik bir eğitimle ve öğretmen modelin başarımının %95'iyle. Nötr geri çağırma
0,22'den 0,53'e çıkıyor. Doyum eğrisi gereken etiket miktarını yaklaşık 300 gösteriyor.

## Bulgu 3 — Görev insanlar için de zor

0,71'lik bir skorun ne kadar iyi olduğu, insanların aynı görevde birbirleriyle ne kadar
anlaştığına bağlı. İki finans profesyoneli aynı 100 başlığı bağımsız olarak etiketledi.

| Etiketleyici çifti | Cohen κ |
|---|---|
| İki LLM arasında | 0,679 |
| Araştırmacı ↔ Claude | 0,587 |
| Araştırmacı ↔ Uzman 2 | 0,357 |
| Araştırmacı ↔ Uzman 1 | 0,343 |
| Uzman 1 ↔ Uzman 2 | 0,333 |

Üçünün de bir etikete bağlandığı 56 başlıkta insan oybirliği oranı %42,9 (karşılaştırma
için: Financial PhraseBank'te on altı uzmanın oybirliği %47).

İki sonuç çıkıyor. Birincisi, başlık-tek-başına duygu etiketleme alan uzmanları için de
orta-altı uyumla yapılabilen bir görev. İkincisi ve daha önemlisi: **en yüksek uyum iki
LLM arasında.** Bu bir güvenilirlik göstergesi değil, iki modelin aynı sözcüksel ipuçlarına
aynı biçimde tepki vermesinin sonucu — çoğunluk oyuyla referans kümesi kuran tasarımlar
için bir uyarı.

## Yayına alınan sistem

Başlık önce bir konu-dışı süzgecinden geçiyor (ince ayarlı XLM-R gövdesinden gömme +
lojistik regresyon, makro-F1 0,82); finansla ilgili bulunanlar duygu sınıflandırıcısına
gidiyor. Servis Hugging Face Space üzerinde FastAPI olarak çalışıyor, site ona HTTP ile
soruyor. **Çıkarım tamamen çevrimdışı** — büyük dil modeli yalnızca eğitim verisini
etiketlemek için, bir kez kullanıldı.

Yayına alınan model çok dilli tabandan damıtıldı: gerçek Türkçe başlıklarda 0,684 ± 0,009,
İngilizcede 0,819 ± 0,011. Tek dilli tabandan damıtma Türkçede 0,028 puan daha iyi ama
İngilizceyi bozuyor.

![Araç ekranı](gorseller/arac-ekrani.png)

## Bu depoda ne var

```
ornek-kod/      temsilî kod parçaları (çalıştırılabilir bir hat değil)
ornek-veri/     her sınıftan 15 başlıklık örnek
gorseller/      şekiller ve araç ekran görüntüleri
```

**Ne yok:** tam veri seti, eğitim hattının tamamı, model ağırlıkları ve dönem projesi
raporu. Bu bir vitrin deposudur; veri seti kalıcı bir arşive ayrıca yüklenecektir.

## Sınırlar

488 başlığın etiketi tek kişiden geliyor (uzman örtüşmesi havuzun beşte birinde); uzman
sayısı iki ve güven aralıkları geniş; toplama dönemi yedi hafta ve ABD ara seçimleri ile
Fed gündemine denk geliyor; kaynak dengesizliği belirgin; yalnızca başlık kullanıldı;
transformer koşuları üç tohumla tekrarlandı — yön gösterir, formal anlamlılık testi yerine
geçmez; damıtılmış model öğretmenini geçmiyor (0,712 < 0,748).

## Künye

CENG 587 — Doğal Dil İşleme ve Uygulamaları dönem projesi, Eylül–Aralık 2026.
Hakemli bir yayın değildir.

```
Şama, B. B. (2026). TR-FinHeadline: Türkçe finansal haber başlıkları duygu
değerlendirme kümesi (Sürüm 1.0) [Veri kümesi].
https://burakberksama.com/projeler/finansal-duygu-analizi
```

## Lisans

- `ornek-veri/` ve belgeler: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.tr)
- `ornek-kod/`: MIT

Başlık metinlerinin kendisi CC BY 4.0 kapsamı **dışındadır**; telifleri yayımlayan haber
kuruluşlarına aittir ve burada araştırma amacıyla, kaynak bilgisiyle birlikte
alıntılanmıştır.
