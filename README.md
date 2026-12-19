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

`Esc` çizimi iptal eder, `Ctrl+Z` son işlemi geri alır (parça ekleme, tüm parçaları silme,
derinlik çevirme). 3D görünümdeki taşıma, döndürme ve ölçekleme geri alınmaz. Fare tekerleği yakınlaştırır,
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

### Seçime parça oturtma (AI)

Seçim kabul edildikten sonra **Fit part to selection (AI)** düğmesi, çizgi çizmeden seçime
uyan bir parça ekler. Program seçimin şeklinden üç çizgiyi kendisi çıkarır. Yuvarlak parçada
uçtaki elipsi ve ortadan geçen düz ekseni bulur. Kutuda altıgen dış hattı ve görünen yüzü bulur.
Birkaç yorumu dener ve seçime en iyi oturanı seçer. Durum çubuğu seçilen şekli ve boyut kipini
yazar (ör. "box section · straight axis · constant size"). Eklenen parça elle çizilmiş gibi
düzenlenir, `Ctrl+Z` ile geri alınır. Şimdilik tek parçalı, düz eksenli nesneler için: teneke
kutu, koni biçimli bardak, sandık, şişe gövdesi. Kapaklı şişe gibi birden fazla parçalı bir seçimde
"No round or box shape fits" der; onu **Suggest parts** böler.

### Parça önerisi (AI)

**Suggest parts (AI)**, fotoğraftaki nesneyi parçalara ayırıp her birinin 3D süpürmesini
çizer. Önce renkli numaralı bölgeler görünür, sonra süpürmeler teker teker eklenir. Sağdaki
listede "Part 1 · round section · straight axis" gibi bir satır vardır. Düzenlemek için
önce listeden parçayı seç: fotoğrafta yalnızca o parçanın tutamaçları oynar. Üst üste
binen bölgelerde tıklamak seçimi başka parçaya kaçırmaz. Alttaki ikinci görünüm
yandan bakar, böylece kapak gövdenin üstünde mi yoksa havada mı belli olur.

`Enter` hepsini kabul eder, `Esc` taslağı siler. Kabul edilen parçalar elle çizilmiş gibi
düzenlenir. `Ctrl+Z` kabul edilen parçaların hepsini bir adımda siler. Parça henüz oturmamışsa
listede "unresolved" yazar; eğri parçalar (kulp) sonraki adımda düzelir.

Kabul etmeden önce taslak düzeltilir. Listeden bir parça seçince sağda **Shape**, **Axis** ve
**Size** kutuları vardır: Auto önerilen süpürmeyi bırakır, Round veya Box listedeki o şekli
seçer, yoksa parçayı yeniden uydurur. Seçili parçanın üstünde s1, s2, s3 ve eksen tutamaçları
görünür; birini sürüklemek yalnızca o parçayı canlı yeniden çizer. **Split** ile parçanın
üstünden bir çizgi çekilir, **Merge** dokunan parçayı birleştirir, **Brush +** / **Brush -**
maskeyi boyar, **Add part** kaçan bir parçaya tıklayınca seçim modeliyle yeni bölge ekler.
**Exclude** parçayı gri yapar ve kabulün dışında bırakır. "unresolved" bir parça varken
**Accept all** kapalıdır: o parçayı seçip üç çizgiyi elle çiz, ya da dışarıda bırak. Çizim
o parçanın maskesine yapışır. "review" yazan parçada diğer şekil de soluk çizilir.

Eğri parçalar (kupa kulpu, bükülmüş boru) iskeletlerinden bulunur. Listede
"round section · curved axis" yazar. Kulpun gövdeye değen uçları birleşimdir; kulp
gövdeye bağlanır ve yandan bakışta iki uç da gövdeye oturur. Suggest parts her ucu ayrı
bir birleşim olarak gövdenin yüzeyine oturtur; elle sürüklemek yalnızca düzeltmek içindir.
Bir uç başka parçaya değmiyorsa serbest kalır. Görüntü hem birleşim hem de önde geçen
bir parça gibi okunabiliyorsa uç "review" olur: tıklamak bağlar, Shift+tıklamak serbest
bırakır. **Lock** seçili parçayı sabitler. Bir uca tıklamak o birleşimi sabitler
(turkuaz) ve diğer parçayı kilitler.
Diğer ucu sürüklemek eğriyi yeniden şekillendirir; sabitlenen uç yerinde kalır. İki uç
da sabitken ortaya sürüklemek yalnızca kıvrımı değiştirir. Yandaki görünümde bir ucu
yatay sürüklemek yalnızca o ucun derinliğini değiştirir. Kabul, kayıt ve yeniden
açmada parent, kilit ve sabitlenen uçlar korunur.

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
  - Detay seviyesi seçilebilir. "All levels, one file each" seçilirse `_LOD0`, `_LOD1`, `_LOD2`
    diye üç dosya yazılır. "All levels in one file (Unity LOD Group)" seçilirse tek dosya yazılır,
    içindeki nesneler `<parça>_LOD0`, `<parça>_LOD1`, `<parça>_LOD2` adını alır.
  - **Add physics colliders** açıksa:
    - Dosyaya (`.glb` ve `.obj`) `-convcolonly` ile biten collider nesneleri eklenir. **Godot**
      bunları içe aktarırken otomatik olarak çarpışma şekline çevirir. **Unity**'de aynı işi
      `unity/Editor` klasöründeki betik yapar (aşağıda). Blender'da ekstra nesne olarak
      görünürler, gizlenebilirler.
    - `<ad>_colliders.json` dosyasına tam kutu/silindir ölçüleri yazılır. Collider'ları kendi
      script'iyle eklemek isteyen motorlar için.

### Unity'de kullanma

1. Depodaki `unity/Editor` klasörünü Unity projesinde `Assets` altına kopyala. Klasörün adı
   `Editor` kalmalı, Unity editör betiklerini ancak öyle tanır.
2. Uygulamada **Export**'a bas. Detail için **All levels in one file (Unity LOD Group)** seç,
   **Add physics colliders** açık kalsın.
3. Yazılan dosyaları Unity projesinin `Assets` klasörüne at:
   - `.obj` seçtiysen yanındaki `.mtl`, `_texture.png` ve `_colliders.json` ile birlikte. Unity
     `.obj` dosyasını kendisi okur, ek paket gerekmez. Collider'lar ve LOD Group doğrudan modelin
     üstüne gelir. (Unity parçaları `.obj` içindeki `g` satırlarından ayırır; export bunları yazar.)
   - `.glb` seçtiysen önce Package Manager'dan **glTFast** paketini kur
     (`com.unity.cloud.gltfast`); Unity `.glb` dosyasını tek başına okuyamaz. glTFast'in içe
     aldığı model değiştirilemediği için betik yanına `<ad>_physics.prefab` yazar. Sahneye onu koy.
     Bu prefab `.glb` her değiştiğinde yeniden yazılır, kendi eklemelerini onun bir variant'ında tut.
4. Model 1×1×1 birime sığar (Unity'de 1 metre), zemine oturur, önü +Z'ye bakar.

Betik (`ThreeSweepImport.cs`) adı `-convcolonly` ile biten her nesneye dışbükey bir
**Mesh Collider** ekler ve o nesneyi çizilmez yapar; `_LOD0`, `_LOD1`, ... nesnelerinden bir
**LOD Group** kurar. Collider'lar sabittir. Modelin düşmesi ve itilmesi için köküne bir
**Rigidbody** ekle.

Çalıştığını denemek için aynı klasördeki `ThreeSweepCheck.cs` kullanılır: Unity'de
**Tools > 3-Sweep > Check colliders**, ya da komut satırından

```bash
Unity -batchmode -projectPath <proje> -executeMethod ThreeSweep.ThreeSweepCheck.Run -logFile -
```

Projedeki her export için collider sayısına ve yerine bakar, modele ışın gönderir, top fırlatır,
modeli Rigidbody ile zemine bırakır ve sonucu PASS / FAIL diye yazar. Model ile collider'larının
yan yana bir resmini proje klasöründeki `Checks` klasörüne kaydeder.

`.obj` yolu Unity 6000.0.38 ile bu kontrolden geçirildi (roket görselinden bir model, kutulardan
bir masa, içi boş bir kupa). `.glb` yolu glTFast kurulu bir projede henüz denenmedi.

## Kod yapısı

| Dosya | İçerik | Makalede |
|---|---|---|
| `threesweep/geometry.py` | Koordinatlar, kamera, vektör yardımcıları | – |
| `threesweep/edges.py` | Fotoğrafı açma, Canny kenarları, kenara yapışma (ray casting) | Bölüm 3–4 |
| `threesweep/primitives.py` | İlk iki çizgiden 3D daire ya da dikdörtgen profil | Bölüm 4 "Profile", Ek A |
| `threesweep/sweep.py` | Profili eksen boyunca taşıma ve kenarlara yapıştırma, boyut kısıtları | Bölüm 4 "Sweeping" |
| `threesweep/mesh.py` | Parçalardan kapalı mesh, fotoğraftan doku koordinatları, parça düzenleme | Bölüm 6 (doku) |
| `threesweep/gameready.py` | LOD seviyeleri ve fizik collider'ları | Bizim eklememiz |
| `threesweep/model.py` | Fotoğraf + parçalar, proje dosyası | – |
| `threesweep/fitting.py` | Bir parçanın bölgesinden üç çizgiyi çıkarma (yuvarlak ve kutu, düz eksen) | Bizim eklememiz |
| `threesweep/scoring.py` | Aday parçaları görüntüye çizip bölgeyle karşılaştırma ve sıralama | Bizim eklememiz |
| `threesweep/foreground.py` | Nesneyi seçim, şeffaflık veya düz arka plandan bulma | Bizim eklememiz |
| `threesweep/proposals.py` | Nesneyi MobileSAM ızgara istemleriyle parçalara ayırma | Bizim eklememiz |
| `tools/propose_parts.py` | Önerilen parçaların renkli önizlemesi (uygulama dışı) | Bizim eklememiz |
| `threesweep/draft.py` | Taslak parçalar, bağlanma sırası, tek adımda kabul | Bizim eklememiz |
| `threesweep/draft_panel.py` | Taslak listesi (renk, şekil, kabul / çıkar) | Bizim eklememiz |
| `threesweep/draftview.py` | Taslağın renkli 3D görünümü ve sabit yan görünüm | Bizim eklememiz |
| `threesweep/segmentation.py` | Tıklamayla nesne seçimi (MobileSAM, ONNX Runtime) | – |
| `threesweep/depth.py` | Derinlik önerisi (Depth Anything V2 Small, ONNX Runtime) | – |
| `threesweep/texture.py` | Dokuda arka planı nesnenin renkleriyle doldurma | – |
| `threesweep/export.py` | GLB / OBJ dışa aktarma | – |
| `unity/Editor/` | Unity betikleri: export'u içe alırken collider ve LOD Group kurma, collider kontrolü | Bizim eklememiz |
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
4. Yeni özellikler: SAM ile nesne seçimi, monodepth ile derinlik önerisi, parçaları tek
   kapalı mesh'te birleştirme, Godot/Blender eklentisi
