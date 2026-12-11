# Örnek kod

Bu dosyalar çalıştırılabilir bir hat değil, **okunmak için** seçilmiş parçalardır.
`finsent` paketinden import ederler; o paket bu depoda yoktur.

| Dosya | Ne gösteriyor |
|---|---|
| `pipeline.py` | İki kademeli çıkarım: konu-dışı süzgeci → duygu sınıflandırıcı. Yayına alınan modelin neden XLM-R damıtması olduğu ve nötr eşiğinin neden uygulanmadığı dosya içinde gerekçeleriyle yazılı. |
| `konu_disi_suzgeci.py` | Gömme + lojistik regresyonla az örnekli sınıflandırma. 46 konu-dışı örnekle TF-IDF yetersiz kalırken gömmelerin neden yettiği ve süzgecin neden LLM etiketiyle değil insan etiketiyle eğitildiği açıklanıyor. |
| `ikinci_asama_egitim.py` | Çalışmanın ana bulgusunu üreten koşu: kıyaslama verisiyle eğitilmiş modelin LLM etiketli gerçek başlıklarla ikinci aşamada ince ayarı, kontrol kollarıyla birlikte. |
| `servis.py` | Yayına alınan çıkarım servisi (FastAPI + Gradio, Hugging Face Space). Model özel bir depodan indiriliyor; süzgecin doğru gövdeyle çalıştığını her yüklemede sınayan bir kanarya var. |

Kod yorumları Türkçedir ve "ne yaptığını" değil "neden böyle yaptığını" anlatır.
