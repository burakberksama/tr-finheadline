# Örnek başlıklar

`ornek_basliklar.csv` — altın standarttan her sınıftan 15'er başlık (toplam 60),
sabit tohumla (42) seçilmiştir. Tam küme 605 başlıktır.

| Sütun | Açıklama |
|---|---|
| `text` | Haber başlığı, olduğu gibi |
| `label` | `positive` · `negative` · `neutral` · `offtopic` |
| `lang` | Dil kodu (`tr`) |
| `source` | Toplandığı akış (ör. `rss:dunya`) |

Etiketler **araştırmacı** etiketleridir; LLM etiketleri referansa oy vermez. Etiketleyici
kimlikleri yayımlanmaz, uyum ölçümlerinde rol kodu kullanılır (Uzman 1 / Uzman 2).

Gerçek sınıf dağılımı dengeli **değildir** — tam kümede konu-dışı 194, nötr 176,
negatif 118, pozitif 117. Buradaki örnek okunabilirlik için dengelenmiştir, bu yüzden
sınıf oranlarına dair bir çıkarım için kullanılmamalıdır.

Başlık metinlerinin telifi yayımlayan haber kuruluşlarına aittir; burada araştırma
amacıyla, kaynak bilgisiyle alıntılanmıştır.
