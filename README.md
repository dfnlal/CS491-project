# CS491 – Fotoğraftan Düzenlenebilir 3D Model Çıkarma

Chen ve arkadaşlarının **3-Sweep** yönteminin (SIGGRAPH Asia 2013) temel sürümü.
Kullanıcı fotoğraftaki nesnenin her parçası için üç çizgi çiziyor, program
bu çizgilerden parçayı 3D'ye çeviriyor. Sonuç tek parça bir mesh değil,
ayrı ayrı düzenlenebilen parçalardan oluşan bir model.

## Kurulum

Python 3.11 ile 3.13 arası bir sürüm gerekiyor (3.13 önerilir).

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
python main.py
```

İstersen fotoğrafı doğrudan da verebilirsin: `python main.py samples/synthetic_cylinder.png`.
`samples/` klasöründe denemek için yapay fotoğraflar var. Yeniden üretmek için:
`python tools/make_samples.py`.

Testler:

```bash
python -m pytest
```

## Kullanım: bir parçayı modellemek

Araç çubuğundan **Cylinder** (silindir) ya da **Cuboid** (kutu) seç, sonra:

1. **Basılı tutup sürükle:** ilk profil çizgisi.
   - Silindir: parçanın bir ucundaki genişliği (elipsin büyük ekseni).
   - Kutu: tabanın bir kenarı.
2. **Fareyi oynat ve tıkla:** ikinci profil çizgisi.
   - Silindir: elipsin ne kadar açık olduğu (küçük eksenin ucu).
   - Kutu: tabanın ikinci kenarı.
3. **Basılı tutup parça boyunca sürükle:** eksen. Sürüklerken parça fotoğraftaki
   kenarlara yapışıyor (önizleme beyaz, bulunan kenar noktaları pembe).
   Bırakınca parça eklenir.

Parçalar birbirine otomatik bağlanır. Yeni bir parçanın ucu daha önce çizilmiş bir parçaya
değiyorsa, derinliği o parçanın eksenine oturacak şekilde ayarlanır. Örneğin kulp kupanın
gövdesine oturur. Kulp gibi parçaları çizerken profile **gövdeyle birleştiği yerden** başla.

Model ayrıca otomatik olarak dik duracak şekilde döndürülür. Fotoğraf genelde biraz yukarıdan
çekildiği için, bu yapılmazsa kupa geriye yatık çıkardı.

`Esc` çizimi iptal eder, `Ctrl+Z` son parçayı siler. Fare tekerleği yakınlaştırır,
sağ ya da orta tuşla sürükleyince görüntü kayar.

Araç çubuğundaki seçenekler (makaledeki kısıtlar):

| Seçenek | Ne yapar |
|---|---|
| Straight axis | Ekseni başlangıçtan bitişe düz çizgi yapar |
| Size along axis: Constant / Linear | Kesitin boyutunu sabit ya da doğrusal değişen tutar. Kenarlar zayıfsa çok işe yarar |
| Flat curves | Eğri silindirleri (ör. kupa kulpu) fotoğraf düzlemine paralel kabul eder. Makalenin varsayımı, varsayılan olarak açık |
| Flip depth | Parça kameraya doğru değil de ters yöne eğik çıktıysa diğer çözümü seçer |
| Show edges / Edge sensitivity | Bulunan kenarları gösterir, hassasiyeti ayarlar |

### Nesne seçimi (AI)

İlk kullanımdan önce model dosyalarını bir kez indir (yaklaşık 145 MB):

```bash
python tools/download_models.py
```

1. **Select object (AI)** düğmesine bas ve nesneye tıkla. Önerilen sınır sarı görünür.
2. Sınır fazla geniş çıktıysa, nesneye ait olmayan yere `Shift` ile tıkla. Eksik kaldıysa eksik yere tıkla.
3. **Accept** (`Enter`) ile kabul et ya da **Reject** (`Esc`) ile reddet. Kabul edilmeyen öneri hiçbir şeyi değiştirmez.

Kabul edilen sınır yeşil çizilir. Parçalar çizilirken, fotoğrafta kenarın belirsiz olduğu yerlerde
bu sınıra yapışır ve nesnenin dışındaki kenarları dikkate almaz. Daha önce çizilmiş parçalar da
yeni sınıra göre yeniden hesaplanır. **Clear selection** seçimi kaldırır. Seçim proje dosyasına
kaydedilir. Model (MobileSAM, Apache 2.0) bilgisayarda çalışır, fotoğraf hiçbir yere gönderilmez.

### Derinlik önerisi (AI)

Fotoğraftan her eğik parçanın kameraya doğru mu yoksa ondan uzağa mı eğildiği kesin
anlaşılamaz (**Flip depth** seçeneği). Parçaları çizdikten sonra **Suggest depth (AI)**
düğmesine bas. Model (Depth Anything V2 Small, Apache 2.0) fotoğrafın derinlik haritasını
çıkarır; ters eğildiğini düşündüğü parçalar sarı çizilir. **Accept** bu parçaları çevirir,
**Reject** hiçbir şeyi değiştirmez. Düz duran, derinliği net olmayan ya da çevrilince
modeli değiştirmeyen parçalar (ör. tek başına dik duran bir silindir) için öneri yapılmaz. Model bilgisayarda çalışır.

### Doku

Doku fotoğraftan alınır. Parçaların kenarındaki ve görünmeyen yüzlerindeki noktalar fotoğrafta
çoğu zaman nesnenin hemen dışına, masaya ya da duvara denk gelir. Bunu önlemek için parçaların
çevresinde nesneye ait olmayan pikseller, nesnenin kendi renkleriyle yeniden boyanır. Nesne
seçimi (AI) kabul edildiyse nesnenin ne olduğunu o sınır belirler, yoksa parçaların kendi sınırı.
**View > Fill background in texture** ile kapatılırsa fotoğrafın orijinal hali kullanılır.
Seçim proje dosyasına kaydedilir.

Parçanın arka yüzü fotoğrafta görünmez; her dilimin arka yarısı aynı dilimin ön yarısından renk
alır, böylece eğik parçalarda da desen ve yazılar aynı yükseklikte kalır. Varsayılan olarak ön yüz
arkada tekrarlanır ve yazılar düz okunur; **View > Mirror texture on the back** ile makaledeki
gibi aynalanır (yanlarda dikiş görünmez, yazılar ters okunur). 3D pencere dokuyu piksel piksel
çizer, bu yüzden yazılar fotoğraftaki kadar nettir.

### Serbest kesitler

Kesiti daire ya da dikdörtgen olmayan parçalar için **Primitive: Free-form** seçilir. Açılan
pencerede kesit, kontrol noktalarından geçen kapalı bir eğri (B-spline) olarak çizilir:
noktalar sürüklenir, eğriye çift tıklayınca nokta eklenir, noktaya sağ tıklayınca silinir.
**Mirror across the dashed line** açıkken sağ yarı sol yarıyı izler. Kendini kesen bir eğri kabul edilmez.

Parça sonra silindir gibi üç adımda çizilir: ilk çizgi kesitin **genişliğini**, ikincisi
**eğimini** (ucun ne kadar açık göründüğünü), üçüncüsü ekseni verir. Taşıma, içini boşaltma, LOD, collider,
kaydetme ve dışa aktarma diğer parçalardaki gibi çalışır. Kesit sonradan 3D görünümdeki
**Edit cross-section...** düğmesiyle değiştirilebilir. İçi boş parçada dar bir boyun varsa
duvar, iç boşluk bölünmeyecek kadar inceltilir.

### Dış hattan parça

Üç çizgiyle çizilemeyen parçalar, dış hattı fotoğrafın üstünde köşe köşe tıklanarak oluşturulur.
İlk noktaya tıklamak ya da `Enter` hattı kapatır, `Backspace` son noktayı siler, `Esc` iptal eder.

- **Outline: flat** kameraya bakan yassı parçalar içindir (ör. roketin ayağı). Kalınlık fotoğraftan
  bilinemediği için ince başlar, 3D görünümde **Scale Z** ile ayarlanır.
- **Outline: round** yandan görünen yuvarlak parçalar içindir (ör. roketin gövdesi). Hat, simetri
  ekseni etrafında döndürülür. Yüzeydeki çizimler (pencere, gölge) genişliği bozmaz.

### 3D görünüm ve düzenleme

**Show 3D** (`Ctrl+3`) modeli ayrı bir pencerede gösterir. Listeden bir parça seçip
taşıyabilir, döndürebilir ya da ölçekleyebilirsin. Diğer parçalar değişmez; örneğin
masa tablasını büyütünce bacaklar olduğu gibi kalır. Seçili parçanın ekseni sarı çizilir.
Doku, parçanın fotoğraftaki yerinden alındığı için düzenlemeden sonra da parçanın üstünde kalır.

**İçi boş parçalar:** Parçayı seçip **Hollow** kutusunu işaretlersen parçanın bir ucu açılır ve
içi boşaltılır. Bardak, kupa ve vazo gibi nesneler için kullanılır.
- **Wall thickness:** duvar kalınlığı, parçanın yarıçapının yüzdesi olarak (%3–%80). Taban da
  aynı kalınlıkta olur ve kapalı kalır.
- **Open end:** hangi ucun açık olacağı. *Profile end*, profili çizdiğin uçtur (kupada genelde üst).

Collider'lar da buna uyar: bir taban ve etrafında ince duvar parçaları oluşur, böylece oyunda
kupanın içine bir şey konabilir.

### Oyuna hazır çıktı: LOD ve collider

Her parçanın bir silindir ya da kutu olduğu bilindiği için iki şey neredeyse bedavaya geliyor.
Yapay zekanın ürettiği tek parça bir mesh'ten bunları elde etmek zor:

- **LOD (detay seviyeleri):** Kesitteki nokta sayısı azaltılıyor ve sadece şekli korumak için
  gereken dilimler tutuluyor (Douglas–Peucker). Düz ve kalınlığı sabit bir parça için iki uç
  yeterli. Örnek silindir: High 4.320, Medium 64, Low 32 üçgen.
- **Collider:** Her parça, ekseninin yeterince düz olan her bölümü için bir dışbükey (convex)
  parçayla kaplanıyor. Kıvrık boru 4 parça, kutu ve düz silindir 1 parça oluyor. Ayrıca her
  collider için tam ölçüler (kutu ya da silindir, merkez, dönüş, boyut) çıkarılıyor. 3D'de
  yapılan düzenlemeler collider'lara da uygulanıyor.

3D görünümde **Detail level** ile seviyeler arasında geçip üçgen sayılarını görebilir,
**Show colliders** ile collider'ları yeşil olarak gösterebilirsin.

### Kaydetme ve dışa aktarma

- **File > Save project** (`.json`): çizgileri ve düzenlemeleri saklar, sonra açıp devam edebilirsin.
- **Export** (`.glb` ya da `.obj`): Godot, Unity ve Blender için. Her parça dosyada ayrı bir
  nesne olarak kalır. Model Y yukarı olacak şekilde, 1×1×1 kutuya sığacak boyutta ve
  zemine (Y = 0) oturmuş olarak kaydedilir. Fotoğraf doku olarak eklenir.
  - Detay seviyesi seçilebilir. "All levels" seçilirse `_LOD0`, `_LOD1`, `_LOD2` diye üç dosya yazılır.
  - **Merge parts into one closed mesh** açıksa bütün parçalar tek bir kapalı mesh'te birleştirilir
    ve içeride kalan yüzeyler silinir. Proje dosyası parçaları ayrı tutmaya devam eder. Birbirine
    değmeyen parçalar varsa program bunu söyler. Manifold kütüphanesini (Apache 2.0) kullanır.
  - **Add physics colliders** açıksa:
    - `.glb` dosyasına `-convcolonly` ile biten collider nesneleri eklenir. **Godot** bunları
      içe aktarırken otomatik olarak çarpışma şekline çevirir. Blender'da ekstra nesne olarak
      görünürler, gizlenebilirler.
    - `<ad>_colliders.json` dosyasına tam kutu/silindir ölçüleri (serbest kesitte dışbükey
      parçaların köşeleri) yazılır. Unity gibi motorlarda
      collider'ları bir script ile eklemek için.

Kaydedilmemiş parça varken yeni fotoğraf ya da proje açmak, bütün parçaları silmek veya pencereyi
kapatmak isteyince program önce sorar. Bozuk bir dosya ya da dolu bir disk açık olan işi bozmaz.
Kaydetme yarıda kalırsa eski proje dosyası olduğu gibi durur.

## Kod yapısı

| Dosya | İçerik | Makalede |
|---|---|---|
| `threesweep/geometry.py` | Koordinatlar, kamera, vektör yardımcıları | – |
| `threesweep/edges.py` | Fotoğrafı açma, Canny kenarları, kenara yapışma (ray casting) | Bölüm 3–4 |
| `threesweep/primitives.py` | İlk iki çizgiden 3D daire ya da dikdörtgen profil | Bölüm 4 "Profile", Ek A |
| `threesweep/sweep.py` | Profili eksen boyunca taşıma ve kenarlara yapıştırma, boyut kısıtları | Bölüm 4 "Sweeping" |
| `threesweep/freeform.py` | Serbest kesitler: B-spline eğri, kapak, duvar, LOD ve collider kuralları | Bizim eklememiz |
| `threesweep/outline.py` | Dış hattan düz levha ya da dönel parça | Bizim eklememiz |
| `threesweep/section_editor.py` | Serbest kesit düzenleyicisi (PyQt6) | – |
| `threesweep/union.py` | Dışa aktarırken parçaları tek kapalı mesh'te birleştirme (Manifold) | Bizim eklememiz |
| `threesweep/files.py` | Güvenli kaydetme, kaydedilmemiş değişikliği bulma | – |
| `threesweep/mesh.py` | Parçalardan kapalı mesh, fotoğraftan doku koordinatları, parça düzenleme | Bölüm 6 (doku) |
| `threesweep/gameready.py` | LOD seviyeleri ve fizik collider'ları | Bizim eklememiz |
| `threesweep/model.py` | Fotoğraf + parçalar, proje dosyası | – |
| `threesweep/segmentation.py` | Tıklamayla nesne seçimi (MobileSAM, ONNX Runtime) | – |
| `threesweep/depth.py` | Derinlik önerisi (Depth Anything V2 Small, ONNX Runtime) | – |
| `threesweep/texture.py` | Dokuda arka planı nesnenin renkleriyle doldurma | – |
| `threesweep/export.py` | GLB / OBJ dışa aktarma | – |
| `threesweep/app.py` | Çizim arayüzü (PyQt6) | – |
| `threesweep/view3d.py` | Uygulama içindeki 3D görünüm ve parça düzenleme (pyqtgraph) | – |
| `threesweep/viewer.py` | Alternatif 3D görüntüleyici (Polyscope) | – |
| `threesweep/synthetic.py` | Gerçek boyutu bilinen yapay test fotoğrafları | – |
| `tests/` | Otomatik testler (boyut doğruluğu, mesh, dışa aktarma, arayüz) | – |

## Makaleden farklar ve basitleştirmeler

Bu sürüm uçtan uca çalışan bir başlangıç. Makaleye göre bilerek basitleştirilen yerler:

- **Kamera ortografik.** Makale perspektif kamera kullanıyor (varsayılan 45° görüş açısı).
  Ortografikte derinlik görüntüyü değiştirmediği için matematik çok sadeleşiyor. Perspektif
  eklenecekse `geometry.project` ve `sweep.py`'deki derinlik adımı değişmeli.
- **Kenar bulma Canny ile.** Makale gPb konturlarını kullanıyor. Daha iyi bir kenar
  haritası `EdgeMap.__init__` değiştirilerek eklenebilir.
- **Eğri eksenler bir düzlemde.** Makaledeki gibi eksen bir düzlemde kabul ediliyor. Eğri
  silindirlerde bu düzlem varsayılan olarak fotoğrafa paralel ("Flat curves").
- **Parçalar arası kısıtlar basit.** Makaledeki paralellik, eş doğrusallık, eş düzlemlilik
  optimizasyonu (Bölüm 5) yok. Yerine iki basit kural var: birbirine değen parçalar derinlikte
  birleştiriliyor, model ana parçasına göre dik duracak şekilde döndürülüyor.
- **Post-snapping yok.** Makalede her parçadan sonra küçük bir hizalama araması yapılıyor (±%10).
- **Kopyala-yapıştır, küre primitifi, arka plan doldurma (inpainting) yok.**
- **İçi boş parçalar bizim eklememiz.** Makale içi boş nesneleri desteklemiyor. İç yüzeyin ve
  ağız kenarının dokusu da fotoğraftan izdüşümle alınıyor, o yüzden gerçekçi olmayabilir.
- **Arka yüz dokusu:** ortografik izdüşüm sayesinde arka yüz ön yüzün aynası oluyor, makaledeki
  simetri varsayımıyla aynı sonuç. Görünmeyen yan yüzlerdeki boşluklar doldurulmuyor.

## Bilinen sorun: Windows Smart App Control ve Polyscope

Smart App Control açık olan Windows bilgisayarlarda Polyscope'un DLL'i engelleniyor
("An Application Control policy has blocked this file"). Bu yüzden uygulamanın 3D
görünümü pyqtgraph ile yazıldı ve Polyscope'a ihtiyaç duymuyor. Polyscope çalışan
bilgisayarlarda **View > Show 3D in Polyscope** ile o görüntüleyici de açılabilir.

## Sonraki adımlar için öneriler

1. Gerçek fotoğraflarla deneme (sade arka plan, net kenarlar), çıkan sorunları not etme
2. Perspektif kamera ve bakış açısı ayarı
3. Parçalar arası kısıt optimizasyonu (Bölüm 5): masa bacaklarının paralel olması gibi
4. Yeni özellikler: SAM ile nesne seçimi, monodepth ile derinlik önerisi, Godot/Blender eklentisi
