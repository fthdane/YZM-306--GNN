# GNN ile Cora Atif Agi Uzerinde Dugum Siniflandirma

**Ders:** Derin Ogrenme
**Konu:** GCN, GAT ve GraphSAGE'in Cora veri seti uzerinde karsilastirmali analizi
**Ortam:** Saf PyTorch (hicbir GNN-ozel kutuphane kullanilmadan)
**Yazar:** Fatih DANE — Ostim Teknik Universitesi — Final Projesi
**Danisman:** Dr. Ogr. Uyesi Murat SIMSEK

---

## Icindekiler

1. [Projenin Amaci ve Genel Bakis](#1-projenin-amaci-ve-genel-bakis)
2. [Klasor Yapisi (Detayli)](#2-klasor-yapisi-detayli)
3. [Hizli Baslangic](#3-hizli-baslangic)
4. [Yerel Ortamda Calistirma](#4-yerel-ortamda-calistirma)
5. [Cora Veri Seti — Derinlemesine](#5-cora-veri-seti--derinlemesine)
6. [Uc GNN Mimarisi — Matematiksel ve Pratik](#6-uc-gnn-mimarisi--matematiksel-ve-pratik)
7. [Implementasyon Detaylari (Sifirdan PyTorch)](#7-implementasyon-detaylari-sifirdan-pytorch)
8. [Hiperparametreler — Tum Liste ve Gerekce](#8-hiperparametreler--tum-liste-ve-gerekce)
9. [Egitim Cikartim Akisi](#9-egitim-cikartim-akisi)
10. [Beklenen Sonuclar](#10-beklenen-sonuclar)
11. [Cikti Klasorunun Yapisi (sonuclar/)](#11-cikti-klasorunun-yapisi-sonuclar)
12. [Sonuclari Yorumlama Rehberi](#12-sonuclari-yorumlama-rehberi)
13. [Notebook Kullanimi (GNN_Analiz.ipynb)](#13-notebook-kullanimi-gnn_analizipynb)
14. [Sik Sorulan Sorular ve Tuzaklar](#14-sik-sorulan-sorular-ve-tuzaklar)
15. [Referanslar](#15-referanslar)

---

## 1. Projenin Amaci ve Genel Bakis

Bu projede **uc temel Graph Neural Network mimarisi** — GCN (Kipf & Welling, 2017), GAT (Velickovic et al., 2018) ve GraphSAGE (Hamilton et al., 2017) — Cora atif agi uzerinde **yari denetimli dugum siniflandirma** gorevi icin **sifirdan PyTorch ile** implemente edildi ve ayni hiperparametre cercevesinde karsilastirildi.

### Yari denetimli dugum siniflandirma nedir?
Cora gibi atif aglarinda 2.708 makale (dugum) var, ama yalnizca 140 tanesi etiketli. Geri kalanlar ya **dogrulama** (500 dugum), ya **test** (1.000 dugum) ya da **etiketsiz** (1.068 dugum) olarak isaretli. GNN'ler etiketli dugumlerden ogrenip, **graf yapisini kullanarak** etiketsiz dugumlere bilgi yayar. Bu nedenle "yari denetimli": tum graf egitim sirasinda goruluyor (komsuluk yapisi dahil), ama yalnizca kucuk bir alt kume etiketli.

### Bu projede neden 3 mimari karsilastiriliyor?
Cunku bu uc model **GNN literaturunun temel taslarini** temsil ediyor:
- **GCN**: en sade — komsulara esit (derece-normalize) muamele
- **GraphSAGE**: orta — komsulari topluyor + dugumun kendi temsilini ayri kanalda saklıyor (concat)
- **GAT**: en karmasik — her komsuya ogrenilebilir attention agirligi atiyor

"Daha karmasik mimari her zaman daha iyi midir?" sorusuna pratik bir cevap veriyoruz.

### Hicbir GNN-ozel kutuphane kullanilmadi
Cogu GNN projesi `torch_geometric`, `dgl`, `cogdl` gibi hazir kutuphaneler kullanir. Bu projede **hicbiri yok**. Tum mesaj-iletme islemleri saf `torch.scatter_add_` / `index_select` / `scatter_reduce_` ile sifirdan implemente edildi. Boylece:
- Her satirin ne yaptigi tamamen seffaf
- Egitimsel deger maksimum
- Bagimlilik yonetimi cok basit (sadece `torch`, `numpy`, `sklearn`, `matplotlib`, `pandas`)

---

## 2. Klasor Yapisi (Detayli)

```
GNN/
|
|-- gnn/                            # ana notebook paketi (proje kaynak kodu)
|   |
|   |-- veri/                       # veri yukleme ve mesaj-iletme yardimcilari
|   |   |-- __init__.ipynb
|   |   |-- cora.ipynb              # Cora yukleyici (Planetoid pickle formati parse'i)
|   |   |-- mesaj.ipynb             # scatter_add tabanli mesaj-iletme cekirdek fonksiyonlari
|   |
|   |-- katmanlar/                  # GNN katmanlarinin sifirdan implementasyonlari
|   |   |-- __init__.ipynb
|   |   |-- gcn.ipynb               # GCNKatman: simetrik normalize + lineer
|   |   |-- gat.ipynb               # GATKatman + GATKatmanConcat + GATKatmanMean
|   |   |-- sage.ipynb              # SAGEKatman (mean / max / sum aggregator)
|   |
|   |-- modeller/                   # 2-katmanli tam modeller
|   |   |-- __init__.ipynb
|   |   |-- modeller.ipynb          # GCN, GAT, GraphSAGE siniflari + model_olustur fabrika
|   |
|   |-- egitim/                     # egitim, metrik, gorsellestirme
|       |-- __init__.ipynb
|       |-- egitici.ipynb           # egitim dongusu, early stopping, test
|       |-- metrikler.ipynb         # sklearn tabanli metrik hesaplama, JSON kaydetme
|       |-- gorseller.ipynb         # tum matplotlib grafiklerini ureten fonksiyonlar
|
|-- main.ipynb                      # tek notebook ile full pipeline (Cora yukle -> 3 model egit -> tum ciktilar)
|
|-- Colab_Egitim.ipynb              # Google Colab'de calistirma notebook'u (bash hucreleri ile)
|-- GNN_Analiz.ipynb                # sonuclari okuyup analiz eden notebook (gorseller + tablolar + yorumlar)
|
|-- veri_klasoru/                   # ham veri seti dizini
|   |-- Cora/
|       |-- raw/                    # ham Cora dosyalari (otomatik indirilir, ~5 MB)
|           |-- ind.cora.x          # eğitim ozellikleri (sparse pickle)
|           |-- ind.cora.tx         # test ozellikleri
|           |-- ind.cora.allx       # tum (etiketli + etiketsiz) ozellikler
|           |-- ind.cora.y          # eğitim etiketleri (one-hot)
|           |-- ind.cora.ty         # test etiketleri
|           |-- ind.cora.ally       # tum etiketler
|           |-- ind.cora.graph      # komsuluk listesi (defaultdict pickle)
|           |-- ind.cora.test.index # test dugumlerinin indeksleri
|
|-- sonuclar/                       # main.py calistirildiktan sonra olusur
|   |
|   |-- gcn/                        # GCN'e ait tum ciktilar
|   |   |-- egitim_gecmisi.csv      # her epoch icin loss/acc
|   |   |-- metrikler.json          # ozet metrikler (acc, f1, auc, per-class)
|   |   |-- per_class_metrikler.csv # sinif-bazli precision/recall/f1
|   |   |-- tahminler.csv           # her test dugumu icin gercek/tahmin/olasilik
|   |   |-- siniflandirma_raporu.txt# sklearn classification_report cikti
|   |   |-- egitim_egrileri.png     # train/val loss + accuracy grafigi
|   |   |-- confusion_matrix.png    # ham karisiklik matrisi
|   |   |-- confusion_matrix_normalize.png  # satir-normalize karisiklik
|   |   |-- roc_egrileri.png        # 7 sinifin ROC egrileri + AUC
|   |   |-- pr_egrileri.png         # 7 sinifin Precision-Recall egrileri
|   |   |-- per_class_metrikler.png # sinif-bazli P/R/F1 bar grafigi
|   |   |-- metrik_ozeti.png        # ozet bar grafigi
|   |
|   |-- gat/                        # GAT icin ayni ciktilar
|   |-- graphsage/                  # GraphSAGE icin ayni ciktilar
|   |
|   |-- karsilastirma/              # uc modeli birlestiren karsilastirmalar
|   |   |-- ozet_tablo.csv          # 3 model x 5 metrik
|   |   |-- tum_metrikler.json      # tum metriklerin tek dosyada birlesigi
|   |   |-- karsilastirma_macro.png # macro ortalamali bar karsilastirmasi
|   |   |-- karsilastirma_weighted.png  # weighted ortalamali bar
|   |   |-- tum_egitim_egrileri.png # uc modelin egitim egrilerini yan yana
|   |   |-- tum_confusion_matrix.png# uc modelin karisiklik matrislerini yan yana
|   |   |-- metrik_heatmap.png      # tum metriklerin model x metrik isi haritasi
|   |   |-- radar.png               # 5 ana metrigin orumcek/radar grafigi
|   |
|   |-- checkpoints/                # PyTorch model agirliklari
|       |-- gcn.pt                  # GCN'in en iyi val acc'li state_dict
|       |-- gat.pt
|       |-- graphsage.pt
|
|-- Rapor.pdf                       # final akademik rapor (LaTeX'ten uretilmis)
|-- README.md                       # bu dosya
```

### Her dosyanin gorevi tek satirla

| Dosya | Ne yapar? |
|-------|-----------|
| `gnn/veri/cora.ipynb` | Cora'yi indirir, Planetoid pickle'lari parse eder, `edge_index` olusturur |
| `gnn/veri/mesaj.ipynb` | `scatter_add`, `kenar_softmax`, `gcn_normalize` gibi mesaj-iletme cekirdekleri |
| `gnn/katmanlar/gcn.ipynb` | $H' = \sigma(\tilde D^{-1/2} \tilde A \tilde D^{-1/2} H W)$ tek katman |
| `gnn/katmanlar/gat.ipynb` | Multi-head attention katmani + concat/mean birlesik |
| `gnn/katmanlar/sage.ipynb` | Komsu temsil + kendi temsil concat -> lineer |
| `gnn/modeller/modeller.ipynb` | 2-katmanli tam modeller + `model_olustur` fabrika |
| `gnn/egitim/egitici.ipynb` | Egitim dongusu, val tabanli early stopping, test |
| `gnn/egitim/metrikler.ipynb` | sklearn ile metrik hesaplama, JSON kaydetme |
| `gnn/egitim/gorseller.ipynb` | Tum matplotlib grafikleri ureten fonksiyonlar |
| `main.ipynb` | Tek notebook ile baslangictan sona pipeline |
| `Colab_Egitim.ipynb` | Colab'de calistirma (bash hucreleri ile) |
| `GNN_Analiz.ipynb` | Sonuclari okuyup gorsellestirme + analiz |

---

## 3. Hizli Baslangic

### Secenek A — Google Colab (en kolay, GPU ucretsiz)

1. Bu proje klasorunu **zip'le** ve Colab'a yukle.
2. `Colab_Egitim.ipynb` dosyasini ac.
3. `Runtime > Change runtime type` -> GPU sec (opsiyonel ama hizli).
4. `Runtime > Run all` (Ctrl+F9).
5. **5--10 dakika** icinde `sonuclar/` klasoru tum cikti dosyalariyla dolar.
6. Notebook sonunda `sonuclar.zip` olusur, sag tikla -> indir.

### Secenek B — Yerel Python (kendi makinen)

```bash
# 1) Bagimliliklari kur (PyTorch CPU yeterli, GPU varsa otomatik kullanilir)
pip install torch numpy scikit-learn matplotlib pandas jupyter

# 2) Notebook'u ac ve tum hucrelerini calistir
jupyter notebook main.ipynb
```

Ilk calistirmada Cora dosyalari `veri_klasoru/Cora/raw/` icine **otomatik indirilir** (~5 MB). Sonra ucu de modeli sirayla egitir, `sonuclar/` klasorunu olusturur.

### Secenek C — Sadece analiz (egitim zaten yapildi)

Eger `sonuclar/` klasoru zaten dolu ise (ornegin baska bir bilgisayarda egitilmis ve buraya kopyalanmis):

```bash
jupyter notebook GNN_Analiz.ipynb
```

Notebook tum sonuclari tablolar, gorseller ve yorumlarla sunar.

---

## 4. Yerel Ortamda Calistirma

### Sistem gereksinimleri

| Bilesen | Minimum | Onerilen |
|---------|---------|-----------|
| Python | 3.8+ | 3.10+ |
| RAM | 4 GB | 8 GB |
| Disk | 100 MB | 500 MB |
| GPU | Yok (CPU yeterli) | Herhangi CUDA destekli |
| Egitim suresi (CPU) | $\approx$3 dk (3 model toplam) | — |
| Egitim suresi (GPU) | — | $\approx$45 sn (3 model toplam) |

### Adim adim kurulum

```bash
# 1) Sanal ortam (opsiyonel ama tavsiye edilir)
python -m venv .venv
.venv\Scripts\activate                 # Windows
# source .venv/bin/activate             # Linux/Mac

# 2) Bagimliliklari kur
pip install --upgrade pip
pip install torch numpy scikit-learn matplotlib pandas jupyter

# 3) Calistir (main.ipynb'i ac, tum hucrelerini calistir)
jupyter notebook main.ipynb

# 4) (Opsiyonel) Sonuclari analiz notebook'la incele
jupyter notebook GNN_Analiz.ipynb
```

### `main.ipynb` ne yapar (adim adim)?

1. **Cora veri setini yukler** (`gnn.veri.cora_yukle`). Yoksa GitHub'dan indirir.
2. CUDA varsa GPU'yu, yoksa CPU'yu secer.
3. Her uc model icin (`MODEL_LISTE = ["GCN", "GAT", "GraphSAGE"]`):
   - Tohumu sabitler (`SEED = 42`).
   - Modeli olusturur (`model_olustur(ad, n_ozellik, n_sinif)`).
   - Adam optimizer ile en fazla 200 epoch egitir, val accuracy'de **30 epoch sabir**li early stopping.
   - En iyi val acc agirliklarini geri yukler.
   - Test setinde calistirir, olasilik + tahmin uretir.
   - sklearn ile metrikleri hesaplar (acc, P/R/F1 macro/weighted, AUC, per-class).
   - `sonuclar/<model_adi>/` altina butun ciktilari yazar.
   - `sonuclar/checkpoints/<model_adi>.pt` agirliklarini kaydeder.
4. **Karsilastirma** ciktilarini yazar (`sonuclar/karsilastirma/`):
   - 3 modelin ortak metrik tablosu, JSON
   - Bar/heatmap/radar gorselleri
   - Yan yana confusion matrix
   - Yan yana egitim egrileri
5. Konsola 3 modelin **ozet sonuclarini** yazdirir.

---

## 5. Cora Veri Seti — Derinlemesine

### Genel ozellikler

Cora, **makine ogrenmesi makaleleri arasindaki atif iliskilerinden** olusan bir cizge. Sen et al.~(2008) tarafindan derlenmis ve Yang, Cohen & Salakhutdinov (2016) tarafindan **Planetoid** standardi ile bolunmustur.

| Ozellik | Deger | Aciklama |
|---------|-------|----------|
| **Dugum sayisi** | 2.708 | Her dugum bir bilimsel makale |
| **Kenar sayisi** | 10.556 | Yonsuz hale getirilmis atif (her atif iki yonde) |
| **Ozellik boyutu** | 1.433 | Bag-of-words vektoru (sozluk boyutu) |
| **Sinif sayisi** | 7 | Makalenin ait oldugu konu alani |
| **Egitim dugumu** | 140 | Sinif basina **20 ornek** (cok kucuk!) |
| **Dogrulama dugumu** | 500 | Erken durdurma kriterini hesaplamak icin |
| **Test dugumu** | 1.000 | Final raporlanan metrikler |
| **Etiketsiz dugum** | 1.068 | Egitimde grafa katiliyor ama loss'ta yok |
| **Ortalama derece** | $\approx$3,90 | Ortalama her dugum 3,9 komsuya bagli |
| **Maksimum derece** | 168 | En yuksek atifli makale |
| **Homofili katsayisi** | $\approx$0,81 | Komsular ayni sinifta olma egiliminde (yuksek) |

### 7 sinif

| Etiket | Ad | Test'teki ornek sayisi |
|---|---|---|
| 0 | Case_Based | 130 |
| 1 | Genetic_Algorithms | 91 |
| 2 | Neural_Networks | 144 |
| 3 | Probabilistic_Methods | 319 |
| 4 | Reinforcement_Learning | 149 |
| 5 | Rule_Learning | 103 |
| 6 | Theory | 64 |

**Sinif dengesi:** En kalabalik sinif (`Probabilistic_Methods`, 319 dugum) en kucuk siniftan (`Theory`, 64 dugum) yaklasik **5x** buyuk. Bu, GNN'lerin **cogunluk-sinif onyargisi** kazanma riskini bariz olarak ortaya koyuyor.

### Ozellikler nasil olustu? (Bag-of-words)

Her makalenin ozet metnindeki kelimelerden elde edilen 1.433 boyutlu bir 0/1 vektor. Vektorde 1, ilgili kelimenin makalede en az bir kere gectigini gosteriyor. Yukleme sirasinda **satir-normalize** ediliyor (her dugumun ozellik vektoru toplami 1 olacak sekilde).

### Cizge yapisi

`ind.cora.graph` dosyasi `defaultdict(list)` formatinda, `node_id -> [komşular]` esleme. Yukleme sirasinda:
1. Self-loop'lar cikariliyor (`if kaynak == hedef: continue`).
2. Yonsuz hale getiriliyor (her (a,b) icin (b,a) da ekleniyor).
3. `edge_index` (2, |E|) sekilli `torch.long` tensoru olusturuluyor.

### Planetoid bolusu (cok onemli!)

Cora icin **standart bolusler** vardir:
- **train**: ilk 140 dugum (sinif basina 20).
- **val**: 140--640 arasi dugumler (500 dugum).
- **test**: `ind.cora.test.index` dosyasinda listelenen dugumler.

Farkli bolusler farkli sonuclar verir; bu nedenle Shchur et al. (2018) **birden fazla bolus** kullanmanin onemli oldugunu vurgular. Bu projede tek (standart) bolus kullaniyoruz.

---

## 6. Uc GNN Mimarisi — Matematiksel ve Pratik

Uc model de **2 katmanli** tutuluyor. Cora kucuk ve **over-smoothing** problemi nedeniyle daha derin yapilarda val accuracy dususu izleniyor (Li et al., 2018).

### 6.1 GCN (Graph Convolutional Network)

**Kaynak:** Kipf & Welling, "Semi-Supervised Classification with Graph Convolutional Networks", ICLR 2017.

**Matematiksel form:**
$$H^{(l+1)} = \sigma\!\left(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)}\right)$$

Burada:
- $\tilde{A} = A + I$: self-loop ekli komsuluk matrisi (her dugum kendi mesajini da aliyor)
- $\tilde{D}$: $\tilde A$'nin derece matrisi
- $H^{(l)}$: $l$-inci katmandaki dugum gomulmeleri
- $W^{(l)}$: ogrenilebilir lineer donusum
- $\sigma$: aktivasyon (ilk katmanda ReLU, son katmanda yok)

**Sezgi:** Her dugum, komsularinin ozellik vektorlerinin **derece-normalize edilmis ortalamasini** alip lineer donusume sokuyor. Normalize, derecesi yuksek bir komsunun mesajinin diger komsulara baski yapmasini engelliyor.

**Bu projedeki yapilandirma:**
- Gizli katman: 64 nöron
- Dropout: 0.5 (ilk katman cikisindan sonra)
- Parametre: $1433\times64 + 64\times7 \approx$ 92K

### 6.2 GAT (Graph Attention Network)

**Kaynak:** Velickovic et al., "Graph Attention Networks", ICLR 2018.

**Matematiksel form:**
$$\alpha_{ij} = \frac{\exp\!\left(\text{LeakyReLU}\!\left(a^\top [W h_i \,\Vert\, W h_j]\right)\right)}{\sum_{k \in \mathcal{N}(i)} \exp(\cdots)}$$

$$h_i^{(l+1)} = \sigma\!\left(\sum_{j \in \mathcal{N}(i) \cup \{i\}} \alpha_{ij} \, W h_j\right)$$

**Multi-head:** $K$ adet attention paralel hesaplaniyor, ilk katmanda **concat** ile birlestiriliyor (`[head_1; head_2; ...; head_K]`), son katmanda **mean** ile (averaj alinarak).

**Sezgi:** Her komsu icin ayri bir **ogrenilebilir attention agirligi**. Komsuluk yapisi heterojense (bazi komsular daha "alakali"), GAT bunu yakalar. Cora'da homojen homofili (komsular ayni siniftan olma egiliminde) oldugu icin bu avantaj kucuk.

**Bu projedeki yapilandirma:**
- Ilk katman: 8 head x 8 boyut concat -> 64 boyutlu cikti
- Son katman: 1 head, n_sinif boyut, mean
- Dropout: 0.6 (girise + concat sonrasi)
- Attention dropout: 0.5 (alpha'lara)
- LeakyReLU alpha: 0.2
- Parametre: $\approx$93K

### 6.3 GraphSAGE (Sample and Aggregate)

**Kaynak:** Hamilton et al., "Inductive Representation Learning on Large Graphs", NeurIPS 2017.

**Matematiksel form:**
$$h_i^{(l+1)} = \sigma\!\left(W \cdot \left[h_i^{(l)} \,\Vert\, \text{AGG}\!\left(\{h_j^{(l)} : j \in \mathcal{N}(i)\}\right)\right]\right)$$

`AGG` mean / max-pool / LSTM olabilir. Bu projede **mean** kullaniyoruz.

**Sezgi:** GCN'in self-loop'una karsilik, GraphSAGE dugumun kendi temsilini **ayri bir kanalda** saklıyor (concat). Komsuluk sinyali zayifsa bile dugumun bag-of-words vektoru kaybolmuyor — bu **az ornekli siniflarda** belirgin avantaj saglıyor.

**Bu projedeki yapilandirma:**
- Toplayici: mean
- Gizli: 64
- Dropout: 0.5
- Parametre: $\approx$183K (concat sonrasi $W: 2F \rightarrow F'$ oldugu icin GCN'in 2 kati)

### 6.4 Karsilastirma — Mesaj Geçirme Çatisı icinde

Tum bu modeller **mesaj geçirme** (Gilmer et al., 2017) catisi altinda yorumlanabilir:

$$h_i^{(l+1)} = U^{(l)}\!\left(h_i^{(l)},\; \text{AGG}\!\left(\{M^{(l)}(h_i^{(l)}, h_j^{(l)}) : j \in \mathcal{N}(i)\}\right)\right)$$

| Model | Mesaj $M$ | Toplama AGG | Birlestirme $U$ |
|-------|-----------|-------------|------------------|
| GCN | $\frac{1}{\sqrt{d_i d_j}} W h_j$ | sum | $\sigma(\cdot)$ |
| GAT | $\alpha_{ij} W h_j$ | sum | $\sigma(\cdot)$ |
| GraphSAGE | $h_j$ | mean / max / sum | $\sigma(W \cdot [h_i \,\Vert\, m])$ |

---

## 7. Implementasyon Detaylari (Sifirdan PyTorch)

### 7.1 Mesaj-iletme cekirdegi: `scatter_add`

Tum GNN'lerin temelinde "her dugumun komsularinin mesajlarini topla" islemi var. Buna `scatter_add` denir:

```python
def mesaj_topla(edge_index, mesajlar, n_dugum):
    # edge_index: (2, |E|), [0] = kaynak, [1] = hedef
    # mesajlar: (|E|, F)
    cikti = torch.zeros(n_dugum, mesajlar.size(1), ...)
    dst = edge_index[1].unsqueeze(-1).expand_as(mesajlar)
    cikti.scatter_add_(0, dst, mesajlar)
    return cikti
```

`scatter_add_(dim, index, src)` her `(i, j)` icin `cikti[index[i,j], j] += src[i, j]` yapar. Bu, GPU'da O(|E|)'de paralelize olabilen tek operasyon.

### 7.2 GCN normalizasyonu

```python
def gcn_normalize(edge_index, n_dugum):
    edge_index = self_loop_ekle(edge_index, n_dugum)         # A + I
    derece = derece_hesapla(edge_index, n_dugum)             # D~
    derece_inv_sqrt = derece.pow(-0.5)                       # D~^(-1/2)
    derece_inv_sqrt[torch.isinf(derece_inv_sqrt)] = 0.0      # izole dugumler icin
    src, dst = edge_index[0], edge_index[1]
    agirliklar = derece_inv_sqrt[src] * derece_inv_sqrt[dst] # D^-1/2 * A * D^-1/2
    return edge_index, agirliklar
```

Bu fonksiyonun cikisi her kenar icin bir agirlik. GCN katmaninda bu agirligi mesajlara carpip topluyoruz.

### 7.3 Kenar bazli softmax (GAT'in attention'i icin)

GAT'taki softmax, **her dugumun komsularinin** uzerinde aliniyor (tum kenarlar uzerinde degil!). Bu nedenle ozel bir `kenar_softmax` fonksiyonu yazdik:

```python
def kenar_softmax(edge_index, skorlar, n_dugum):
    dst = edge_index[1]
    # Numeric stability: max'i her dugum icin cikar
    max_per_dugum = scatter_reduce(skorlar, dst, reduce="amax")
    exp_skor = (skorlar - max_per_dugum[dst]).exp()
    toplam = scatter_add(exp_skor, dst)
    return exp_skor / toplam[dst]
```

### 7.4 Egitim dongusu — full-batch, val tabanli early stopping

```python
for epoch in range(1, max_epoch + 1):
    # train
    model.train()
    optimizer.zero_grad()
    logits = model(x, edge_index)                            # tum graf
    loss = F.cross_entropy(logits[train_mask], y[train_mask])# sadece 140 dugumde loss
    loss.backward()
    optimizer.step()

    # val
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index)
        val_acc = (logits[val_mask].argmax(-1) == y[val_mask]).float().mean()

    # early stopping
    if val_acc > en_iyi_val_acc:
        en_iyi_val_acc = val_acc
        en_iyi_state = copy.deepcopy(model.state_dict())
        sabirsizlik = 0
    else:
        sabirsizlik += 1

    if sabirsizlik >= sabir:                                 # 30 epoch iyilesme yoksa
        break
```

**Onemli:** `model(x, edge_index)` cagrilirken **tum graf** verilir; loss yalnizca `train_mask` ile filtrelenir. Bu, transduktif yari denetimli ogrenmenin standart yontemi.

---

## 8. Hiperparametreler — Tum Liste ve Gerekce

| | GCN | GAT | GraphSAGE | Gerekce |
|---|---|---|---|---|
| Gizli boyut | 64 | 8 (x 8 head) | 64 | Ilgili makalelerin Cora yapilandirmasi |
| Katman sayisi | 2 | 2 | 2 | Cora kucuk, daha derin -> over-smoothing |
| Dropout | 0.5 | 0.6 | 0.5 | Asiri uyumu sinirlamak icin |
| Attention dropout | — | 0.5 | — | Velickovic et al. 2018 onerisi |
| LeakyReLU alpha | — | 0.2 | — | Velickovic et al. 2018 onerisi |
| Toplayici | — | — | mean | Hamilton et al. 2017 default |
| Optimizer | Adam | Adam | Adam | Standart ML optimizer |
| Learning rate | 0.005 | 0.005 | 0.005 | Kipf & Welling 2017 onerisi |
| Weight decay | 5e-4 | 5e-4 | 5e-4 | L2 regularizasyon, 3 makaleden |
| Max epoch | 200 | 200 | 200 | Pratik tavan |
| Early stopping sabir | 30 | 30 | 30 | Val acc 30 epoch iyilesmezse dur |
| Tohum (seed) | 42 | 42 | 42 | Tekrarlanabilirlik |

### Niye bu degerler?
- Hiperparametreler **orijinal makalelerden** alindi. Sistematik bir hiperparametre araması (grid search / Optuna) **yapilmadi**. Bu bilincli bir kisit: amaç, "varsayilan" yapilandirmada uc modeli karsilastirmak.
- Hiperparametre arama yapilirsa, ozellikle GAT icin (attention dropout, head sayisi, alpha taramasi) muhtemelen $\approx$1--3 yuzde puan kazanim mumkun.

---

## 9. Egitim Cikartim Akisi

`main.ipynb` tum hucreler calistirildiginda neler oluyor:

```
==================================================
Cora veri seti yukleniyor...
  dugum sayisi    : 2708
  kenar sayisi    : 10556
  ozellik boyutu  : 1433
  sinif sayisi    : 7
  egitim dugumu   : 140
  dogrulama dugumu: 500
  test dugumu     : 1000

Cihaz: cpu

==================================================
GCN egitiliyor
==================================================
  parametre sayisi: 92,373
  epoch   1 | loss=1.9474 | train_acc=0.1786 | val_acc=0.2940
  epoch  20 | loss=0.0691 | train_acc=1.0000 | val_acc=0.7660
  epoch  40 | loss=0.0227 | train_acc=1.0000 | val_acc=0.7800
  epoch  60 | loss=0.0188 | train_acc=1.0000 | val_acc=0.7860
  ...
  early stop -> epoch 129 (sabir = 30)
  -> test acc = 0.8170 | f1-macro = 0.8054 | AUC-macro = 0.9693

[GAT ve GraphSAGE icin ayni sirayla...]

==================================================
Karsilastirma ciktilari yaziliyor
==================================================

==================================================
OZET
==================================================
Model             Acc   F1-mac   AUC-mac  Epoch
GCN            0.8170   0.8054    0.9693    129
GAT            0.7840   0.7778    0.9583     73
GraphSAGE      0.7950   0.7883    0.9651     80

Butun ciktilar: .../sonuclar
```

---

## 10. Beklenen Sonuclar

Tek tohum (seed=42) ile, 1.000 dugumluk test seti uzerinde **bu projede elde edilen** sonuclar:

| Metrik | GCN | GAT | GraphSAGE | Lider |
|--------|-----|-----|-----------|-------|
| Accuracy | **0.8170** | 0.7840 | 0.7950 | GCN |
| Precision (macro) | **0.8008** | 0.7687 | 0.7788 | GCN |
| Recall (macro) | **0.8176** | 0.8043 | 0.8060 | GCN |
| F1 (macro) | **0.8054** | 0.7778 | 0.7883 | GCN |
| Precision (weighted) | **0.8303** | 0.8108 | 0.8103 | GCN |
| Recall (weighted) | **0.8170** | 0.7840 | 0.7950 | GCN |
| F1 (weighted) | **0.8195** | 0.7875 | 0.7977 | GCN |
| ROC-AUC (macro) | **0.9693** | 0.9583 | 0.9651 | GCN |
| Erken durdurma epoch | 129 | **73** | 80 | (en hizli durdu) |
| Parametre sayisi | **92K** | 93K | 183K | (en az parametre) |
| Sinif F1 birinciligi | **6/7** | 1/7 | 2/7 | GCN |

**Onemli not:** Bu degerler **tek-koşum** sayilaridir. **Coklu seed**'le (5--10 farkli tohum) sıralama birkaç yüzde puan değişebilir; özellikle GAT--GraphSAGE arasındaki $\approx$1 puanlık fark istatistiksel olarak anlamsız olabilir (Shchur et al., 2018).

### Beklenen sinif-bazli F1 sonuclari

| Sinif | n | GCN | GAT | SAGE | Lider |
|---|---|---|---|---|---|
| 0 — Case Based | 130 | **0.72** | 0.71 | 0.71 | GCN |
| 1 — Genetic Alg. | 91 | **0.81** | 0.74 | 0.78 | GCN |
| 2 — Neural Nets | 144 | **0.89** | **0.89** | 0.86 | GCN/GAT |
| 3 — Prob. Methods | 319 | **0.85** | 0.80 | 0.82 | GCN |
| 4 — Reinf. Learn. | 149 | **0.83** | 0.80 | 0.79 | GCN |
| 5 — Rule Learning | 103 | **0.80** | 0.78 | 0.79 | GCN |
| 6 — Theory | 64 | 0.74 | 0.74 | **0.76** | SAGE |

---

## 11. Cikti Klasorunun Yapisi (sonuclar/)

`main.ipynb` tum hucreler calistirildiktan sonra `sonuclar/` icinde su yapi olusur:

### Her model icin (`sonuclar/{gcn,gat,graphsage}/`)

| Dosya | Format | Aciklama |
|-------|--------|----------|
| `egitim_gecmisi.csv` | CSV | epoch, train_loss, val_loss, train_acc, val_acc |
| `metrikler.json` | JSON | Tum ozet metrikler ve per-class P/R/F1 |
| `per_class_metrikler.csv` | CSV | sinif, precision, recall, f1 |
| `tahminler.csv` | CSV | gercek, tahmin, olasilik_s0...s6 (test setinin tamami) |
| `siniflandirma_raporu.txt` | TXT | sklearn `classification_report` ciktisi |
| `egitim_egrileri.png` | PNG | 2 panelli grafik: loss + accuracy |
| `confusion_matrix.png` | PNG | Ham karisiklik matrisi |
| `confusion_matrix_normalize.png` | PNG | Satir-normalize karisiklik (recall) |
| `roc_egrileri.png` | PNG | 7 sinif icin ROC + AUC |
| `pr_egrileri.png` | PNG | 7 sinif icin Precision-Recall + AP |
| `per_class_metrikler.png` | PNG | Sinif-bazli P/R/F1 bar grafigi |
| `metrik_ozeti.png` | PNG | 5 ana metrigin tek bar grafigi |

### Karsilastirma (`sonuclar/karsilastirma/`)

| Dosya | Aciklama |
|-------|----------|
| `ozet_tablo.csv` | 3 model x 5 metrik kompakt tablo |
| `tum_metrikler.json` | 3 modelin tum metriklerinin tek dosyada birlesigi |
| `karsilastirma_macro.png` | 3 model x 5 metrik macro bar |
| `karsilastirma_weighted.png` | Ayni, weighted ortalamali |
| `tum_egitim_egrileri.png` | 3 modelin egitim egrileri yan yana |
| `tum_confusion_matrix.png` | 3 modelin karisiklik matrisleri yan yana |
| `metrik_heatmap.png` | Tum metrikler model x metrik isi haritasi |
| `radar.png` | 5 ana metrigin orumcek grafigi |

### Checkpoints (`sonuclar/checkpoints/`)

| Dosya | Icerik |
|-------|--------|
| `gcn.pt` | `{"model_state": ..., "model_adi": "GCN", "metrikler": {...}}` |
| `gat.pt` | Ayni |
| `graphsage.pt` | Ayni |

Modeli geri yuklemek icin:

```python
import torch
from gnn.modeller import model_olustur

ckpt = torch.load("sonuclar/checkpoints/gcn.pt")
model = model_olustur("GCN", n_ozellik=1433, n_sinif=7)
model.load_state_dict(ckpt["model_state"])
model.eval()
```

---

## 12. Sonuclari Yorumlama Rehberi

### Acc, F1, AUC ne anlam ifade eder?

- **Accuracy**: Test setindeki dogru tahmin orani. Sinif dengeli degilse yanildiyabilir.
- **F1 (macro)**: Her sinifin F1'inin **esit agirlikli** ortalamasi. Kucuk siniflari da onemsiyor.
- **F1 (weighted)**: Sinif ornek sayisina gore agirliklandirilmis. Cogunluk sinifin etkisi belirgin.
- **ROC-AUC (macro)**: One-vs-rest yaklasimiyla her sinif icin AUC, sonra macro ortalama. **Olasilik siralamasi** kalitesini olcuyor; karar esiginden bagimsiz.

**Bu projedeki onemli gozlem:** AUC sıralaması ve accuracy sıralaması burada aynı çıkıyor (her ikisinde de GCN > SAGE > GAT). Ama AUC değerleri ($\approx$0.96--0.97) accuracy değerlerinden ($\approx$0.78--0.82) çok daha yüksek. Bu, modellerin **olasılık sıralamasında** karar eşiği sonrası sınıflamadan çok daha güçlü olduğunu gösteriyor.

### Karisiklik matrisi nasil okunur?

`confusion_matrix_normalize.png`'de:
- **Satir** $i$ = gercek sinif $i$
- **Sutun** $j$ = tahmin edilen sinif $j$
- Kosegen = recall (her sinifin dogru tahmin orani)
- Kosegenden sapan koyu hucreler = sistematik hata yonleri

Bu projede goze carpan iki kritik karisma:
- **Sinif 6 -> Sinif 0** (Theory -> Case Based): GCN'de %19, SAGE'de yalnizca %11 (SAGE bu hatayi yaklasik %42 azaltiyor — concat tasariminin somut kanitidir)
- **Sinif 3 -> Sinif 4** (Probabilistic -> Reinforcement): Uc modelde de %11 — bu iki konu icerik bakimindan akrabaya benzer

### Egitim egrisi nasil okunur?

- **Train loss** ve **val loss** ayni hizla dustugunde -> saglikli ogrenme
- **Train loss** dusuyor ama **val loss** artyor -> asiri uyum (overfitting)
- **Val loss** baslangictan beri yuksek -> model kapasite veya hiperparametre sorunu
- **Erken durma noktasi** (early stopping epoch'u) val acc'in en yuksek noktasi

GAT'in 73. epoch'ta erken durmasi 'hizli yakinsama' degil; val acc'in **0.77 platosunda takilmasi** sebebiyle. GCN ise 129. epoch'ta dururken 0.79 val acc'a ulasıyor.

---

## 13. Notebook Kullanimi (GNN_Analiz.ipynb)

Bu notebook **egitim sonrasi sonuclari analiz etmek icin** tasarlanmistir. `sonuclar/` klasoru dolu olmali.

### Notebook icerik haritasi

1. **Veri seti istatistikleri**: Cora dugum/kenar sayisi, sinif dagilimi, derece histogrami
2. **Model mimarileri**: 3 modelin matematik formullerinin Markdown ozetleri
3. **Parametre sayisi karsilastirmasi**: Bar grafigi
4. **Egitim egrileri**: Loss/acc her uc model icin yan yana
5. **Train-val acikligi**: Asiri uyumu sayisallastirma
6. **Test metrikleri**: Renkli pandas tablosu
7. **GAT neden geride?** sorusunun derinlemesine analizi
8. **Sinif-bazli F1**: Tablo + bar grafigi + yorumlar
9. **Karisiklik matrisi analizi**: Kritik hata yonleri
10. **ROC-AUC sinif-bazli**: Sinif-bazli AUC tablo + heatmap
11. **Sonuc**: Genel deger ve pratik tavsiye

### Notebook'u acmak

```bash
jupyter notebook GNN_Analiz.ipynb
# veya
jupyter lab GNN_Analiz.ipynb
# Colab'de: dosyayi yukleyip "Runtime > Run all"
```

---

## 14. Sik Sorulan Sorular ve Tuzaklar

### "Sonuclarim makaleyle 1 puanin altinda farkli, neden?"
Tek seed sonuclari $\pm$1--2 yuzde puan oynar. Shchur et al. (2018) bu varyansin nasil olabilecegini gosterdi. Birden fazla seed ile ortalama almak gerekiyor.

### "Egitim cok yavas"
- CPU'da $\approx$3 dakika uc model toplam.
- GPU'da $\approx$45 saniye.
- Eger daha yavassa: log_her parametresini buyut (her 50 epoch'ta bir log).

### "ImportError: No module named 'gnn'"
- Mevcut calisma dizininin proje kokunde oldugundan emin ol (`os.getcwd()` ile kontrol).
- `main.ipynb` veya diger notebook'lar calistiriyorsan ilk hucrede `sys.path.insert(0, os.getcwd())` ekli olmali.

### "Cora indirilmiyor"
GitHub'da kimiyoung/planetoid reposundan iniyor. Internet veya guvenlik duvari sorunlariysa **manuel indirme**:
1. `https://github.com/kimiyoung/planetoid/raw/master/data/ind.cora.{x,tx,allx,y,ty,ally,graph,test.index}` dosyalarini indir.
2. `veri_klasoru/Cora/raw/` altina koy.

### "Sonuclar farkli (deterministic degil)"
- `tohum_ayarla(42)` cagrildigi icin tekrarlanabilir olmali.
- GPU varsa CUDA non-determinism olabilir; tam tekrarlanabilirlik icin `torch.use_deterministic_algorithms(True)` ekleyin.

### "GAT cok bellek kullaniyor"
GAT, her kenar icin attention skoru saklıyor: $|E| \times K = 10556 \times 8 \approx 84.000$ float. Buyuk graflar icin bu hizla buyur. Cora'da problem degil; OGB veya benzeri buyuk veri setlerine geciste sampling tabanli GAT kullanilmali.

### "Modelin son halini PyTorch Lightning'e tasiyabilir miyim?"
Evet. `forward(x, edge_index)` arayuzu standart; `LightningModule` icine `training_step`, `validation_step` saran bir wrapper yazmak yeterli.

### "torch_geometric'le ayni hizda mi?"
Hayir, daha yavas. PyG fused kerneller ve C++ uzantilari kullaniyor; biz saf Python/PyTorch. Cora ve benzeri kucuk graflar icin fark cok kucuk. Buyuk graflara gectiginde PyG tercih edilir.

---

## 15. Referanslar

### Bu projede kullanilan ana mimariler

1. **Kipf, T. N., & Welling, M.** (2017). Semi-Supervised Classification with Graph Convolutional Networks. *ICLR*.
2. **Velickovic, P., Cucurull, G., Casanova, A., Romero, A., Lio, P., & Bengio, Y.** (2018). Graph Attention Networks. *ICLR*.
3. **Hamilton, W. L., Ying, R., & Leskovec, J.** (2017). Inductive Representation Learning on Large Graphs. *NeurIPS*.

### Veri seti

4. **Sen, P., Namata, G., Bilgic, M., Getoor, L., Galligher, B., & Eliassi-Rad, T.** (2008). Collective classification in network data. *AI Magazine*, 29(3), 93--106.
5. **Yang, Z., Cohen, W., & Salakhutdinov, R.** (2016). Revisiting semi-supervised learning with graph embeddings. *ICML*. (Planetoid bolusunun kaynagi.)

### Metodoloji ve kıyaslama

6. **Shchur, O., Mumme, M., Bojchevski, A., & Gunnemann, S.** (2018). Pitfalls of Graph Neural Network Evaluation. *NeurIPS Workshop on Relational Representation Learning*.
7. **Errica, F., Podda, M., Bacciu, D., & Micheli, A.** (2020). A Fair Comparison of Graph Neural Networks for Graph Classification. *ICLR*.

### Teorik catı ve sonraki nesil

8. **Gilmer, J., Schoenholz, S. S., Riley, P. F., Vinyals, O., & Dahl, G. E.** (2017). Neural Message Passing for Quantum Chemistry. *ICML*. (MPNN catısı.)
9. **Defferrard, M., Bresson, X., & Vandergheynst, P.** (2016). Convolutional neural networks on graphs with fast localized spectral filtering. *NeurIPS*. (ChebNet.)
10. **Wu, F., Souza, A., Zhang, T., Fifty, C., Yu, T., & Weinberger, K.** (2019). Simplifying Graph Convolutional Networks. *ICML*. (SGC.)
11. **Xu, K., Hu, W., Leskovec, J., & Jegelka, S.** (2019). How Powerful are Graph Neural Networks? *ICLR*. (GIN.)
12. **Li, Q., Han, Z., & Wu, X.-M.** (2018). Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning. *AAAI*. (Over-smoothing analizi.)

### Optimizasyon ve regularizasyon

13. **Kingma, D. P., & Ba, J.** (2015). Adam: A method for stochastic optimization. *ICLR*.
14. **Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R.** (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR*, 15, 1929--1958.

---

**Lisans:** Bu proje akademik egitim amaciyla yazilmistir. Kod orijinaldir; referans verilen makalelerin formulasyonlarini PyTorch'ta sifirdan implemente eder.

**Iletisim:** fatihdane1@gmail.com
