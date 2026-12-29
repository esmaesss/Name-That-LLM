# Name That LLM: sunum konuşma metni

Bu metin, `NTL_Sunum_Esma.pptx` sunumunun slayt slayt konuşma metnidir. Birinci tekil şahısla, sunumu yaparken söyleyeceğim gibi yazıldı. Her slayt yaklaşık 1–2 dakika sürer; toplam 20–25 dakika.

---

## Slayt 1: Kapak

Merhaba, ben Esma. Bu sunumda Kaggle'daki "Name That LLM" yarışmasında yaptığım çalışmayı anlatacağım. Kaggle kullanıcı adım **esmaal**. Bütün kodlarım, deney kayıtlarım ve yol haritam GitHub'da, `esmaesss/Name-That-LLM` deposunun `model-agents` dalında duruyor. Slaytların altındaki bağlantılar doğrudan ilgili dosyalara gidiyor.

Şu ana kadar 13 gönderim yaptım. En iyi skorum 0.779. Bu sunumda sadece işe yarayanları değil; kendi fikirlerimi, kendi eğittiğim modelleri, yaptığım hataları ve işe yarayacağını düşünüp yaramayan şeyleri de dürüstçe anlatacağım. Bence bu yarışmada en çok şeyi, işe yaramayan denemelerden öğrendim.

---

## Slayt 2: Görev, bir metni hangi model yazdı?

Yarışmanın görevi şu: bize 40 ile 250 kelime arası bir İngilizce metin veriliyor. Bu metni 18 farklı büyük dil modelinden hangisinin yazdığını bulmamız gerekiyor. Modeller arasında Claude, Gemini, GPT, GLM, Kimi ve Qwen aileleri var.

Eğitim verisinde 150 farklı prompt'a verilmiş 2.699 cevap var. Test tarafında yaklaşık 4.000 metin var ve buradaki promptlar eğitimde hiç geçmiyor. Bu çok önemli bir ayrıntı: model, konuyu ezberleyerek değil, yazım tarzını tanıyarak karar vermek zorunda.

Skor "dengeli doğruluk" (balanced accuracy). Yani her modelin doğru tanınma oranı ayrı ayrı hesaplanıp ortalaması alınıyor; her sınıf eşit ağırlıkta sayılıyor.

En zor kısım kardeş modeller. Gemini 3.6, 3.7 ve 3.8 Flash neredeyse aynı biçimde yazıyor. GLM-5.3 ile GLM-5.3-Flash ve Claude Fable-5 de sürekli birbirine karışıyor. Kendi ölçümlerimde hataların yaklaşık dörtte üçü doğru aile içinde kaldı: model "bu Gemini" diyebiliyor ama "hangi Gemini" sorusunda zorlanıyor.

---

## Slayt 3: Skor yolculuğum, 0.738'den 0.779'a

Bu grafikte her nokta bir Kaggle gönderimim. Turuncu kesikli çizgi, şu anki bronz madalya sınırı olan 0.780.

İlk gönderimim NTL-02, public bir notebook'u birebir tekrar çalıştırmaktı; 0.738 aldım. Sonra kendi Gemini Flash uzmanımı ekledim: NTL-07 0.737, NTL-08 0.751 oldu. Grafikteki büyük düşüş NTL-12: kendi eğittiğim Qwen3-4B okuyucusunu bilerek tek başına gönderdim. Amacım teşhisti; kendi modelimin gerçek test üzerinde nerede durduğunu görmek istedim. 0.527 aldı ve bu bana bir şey öğretti: kendi çapraz doğrulamamda 0.563 görünen model, leaderboard'da yaklaşık 0.036 puan daha düşük çıkıyordu.

NTL-15'te iki küçük iyileştirmeyi birleştirdim ve skor düştü, bunu hatalar bölümünde anlatacağım. Sonra doğrulanmış public notebook'ları erkenden göndererek 0.756, 0.776 ve 0.779'a çıktım. Son noktadaki NTL-22 benim kendi deneyimdi: okuyucu payını 0.6'ya düşürdüm, skor 0.774'e indi.

Buradaki ana ders şu: büyük sıçramalar daha güçlü okuyucu modellerden geldi. Benim kendi eklemelerim çevrimdışı testlerde +0.003 ile +0.006 arası kazanç verdi. Ama leaderboard'un kendi gürültüsü yaklaşık ±0.01, yani bu kadar küçük kazançlar orada görünmedi.

---

## Slayt 4: Çalışma kurallarım

Yarışmanın başında dört kural koydum ve her fikri aynı sınavdan geçirdim.

**Birincisi, prompt'a göre gruplanmış 5 katlı çapraz doğrulama.** Aynı prompt'un cevapları hem eğitimde hem testte olursa model konuyu ezberler ve skor yapay olarak şişer. Rastgele bölmede bu oluyordu, bu yüzden her bölmeyi prompt'a göre yaptım.

**İkincisi, iç içe seçim ve bootstrap güven aralığı.** Her ağırlığı ve ayarı iç katlarda seçtim, dış katta ölçtüm. Bir kazancı ancak %95 güven aralığı tamamen sıfırın üstündeyse gerçek saydım. Bu kural beni birkaç kez sahte kazançtan kurtardı.

**Üçüncüsü, önce CPU'da ele, GPU'yu en iyi ikiye sakla.** Kaggle'da haftalık 30 saat GPU hakkı var. Fikirleri önce ucuz yoldan bilgisayarımda taradım; GPU'yu sadece kazanan iki fikre ayırdım.

**Dördüncüsü, public notebook'u sürümünü sabitleyerek kopyala.** Bir notebook'un skoru doğrulanmış tam sürümünü çektim ve hiç değiştirmeden gönderdim. Kaggle'da eşit skorda erken gönderen üstte sıralandığı için hızlı olmak da önemliydi.

---

## Slayt 5: Bölüm, kendi fikirlerim ve kendi eğittiğim modeller

Şimdi sunumun en önemli kısmına geçiyorum: public notebook'ların üstüne kendi kanıtımı eklemeye çalıştığım her şey. Bunların çoğu leaderboard'a yansımadı, ama her birini ölçtüm ve neden işe yaramadığını anladım.

---

## Slayt 6: Fikrim 1, model ajanlarından oluşan hibrit takım

Bu benim kendi fikrimdi. Tek bir büyük model yerine, ajan gibi çalışan küçük modellerden oluşan bir takım kurmak istedim. Her ajan metnin farklı bir yönüne bakıyor: yazım ve noktalama, cümle ritmi, açılış cümleleri, kelime seçimi. Toplam 116 elle tasarlanmış özellik vardı. Bunların üstünde bir yönlendirici (router) var: her model ailesi ve her doğrulama katı için "bu ajanı kullan" ya da "kullanma" kararı veriyor.

Beklentim şuydu: her ajan farklı bir bilgi getirirse, karışan aile içinde doğru modeli ayırmaya yardım eder. Yönlendirici de ajanı sadece işe yaradığı yerde açacağı için zarar vermez.

Sonuç: yönlendirici 20 kararın 18'inde "kullanma" dedi. Skor 0.7098'den yine 0.7098'e gitti, güven aralığı −0.0015 ile +0.0015 arasıydı; yani hiçbir değişiklik olmadı. Öğrendiğim şey şu oldu: büyük dil modeli okuyucuları bu stil bilgisini zaten içeriden görüyor. Ajanlarımın onlara söyleyecek yeni bir şeyi yoktu. Fikrin tasarımı ve dökümü `Model agents.md` dosyasında, kodu `local/hybrid_features.py` içinde.

---

## Slayt 7: Fikrim 2, her modelin "imzası"

İkinci fikrim, her modelin yazarken bıraktığı "imza"yı yakalamaktı: nasıl başladığı, nasıl bitirdiği, cümle uzunluklarının ritmi, noktalama alışkanlıkları. Örneğin Claude metinlerinin yaklaşık %75'inde uzun tire (em dash) var; Gemini'de bu oran neredeyse sıfır.

Grafikte her "görünümü" tek başına ölçtüm. Şans seviyesi 18 sınıfta 0.056. TF-IDF tabanı 0.473 aldı. Fonksiyon kelimeleri ve noktalamadan oluşan "iskelet" 0.378, 27 ritim ölçüsü 0.270 verdi. Açılış ve kapanış cümleleri, zlib sıkıştırma sözlüğü ve Burrows Delta gibi klasik yazar tanıma yöntemleri daha zayıf kaldı.

İlginç kısım sağdaki iki sayı. Ritim özelliklerini basit TF-IDF modeline eklediğimde **+0.021** kazanç aldım ve güven aralığı da sıfırın üstündeydi; yani gerçek bir kazançtı. Ama aynı özellikleri güçlü dil modeli okuyucularından oluşan yığına eklediğimde kazanç **+0.000** oldu. Ders: imza özellikleri zayıf modele yardım ediyor, ama güçlü okuyucu bu bilgiyi zaten yakalıyor.

---

## Slayt 8: Kendi eğittiğim dil modeli okuyucuları

Burada kendi eğittiğim modelleri anlatıyorum. Yöntem, public notebook'lardaki okuyucularla aynıydı: hazır bir dil modelini LoRA ile ince ayardan geçirdim. Önce büyük public veri havuzunda, sonra yarışmanın kendi train.csv verisinde; yani iki aşamalı eğitim.

NTL-09'da bir soruyu test ettim: veriyi kaliteye göre filtrelemek mi daha iyi, rastgele seçmek mi? İkisi neredeyse aynı çıktı: 0.492'ye karşı 0.491. NTL-10'da veri miktarını sınıf başına 3.400 metne çıkardım ve skor 0.555'e yükseldi. Buradan öğrendim ki bu yarışmada verinin miktarı, nasıl seçildiğinden daha önemli.

NTL-11'de ikinci aşamayı 5 katlı olarak eğittim ve 0.563 aldım. Ama bu modeli güçlü yığına eklediğimde skor 0.009 düştü. NTL-13'te daha büyük bir model denedim: Qwen3-14B, iki T4 GPU üzerinde 4-bit QLoRA ile, 9.9 saat eğitim. Tek başına 0.579 aldı, ama yığına eklenince yine 0.007 düşürdü. NTL-14, yani 14B'nin ikinci aşaması, GPU kotam bittiği için tamamlanamadı.

Neden işe yaramadı? Public okuyucular 14 ile 31 milyar parametre arasında ve haftalarca eğitilmiş. Benim modellerim onlara çok benzer hatalar yaptı; yığına yeni bir bilgi getirmedi, sadece gürültü ekledi.

---

## Slayt 9: Gemini Flash uzmanı ve ücretsiz veri üretimi

Bu slaytta en çok karışan üçlü olan Gemini 3.6, 3.7 ve 3.8 Flash için yaptığım üç şeyi anlatıyorum.

**Birincisi, Flash uzmanı.** Sadece bu üç model arasında karar veren ayrı bir TF-IDF sınıflandırıcısı eğittim, üstüne de iç içe doğrulanmış bir sınıf düzeltmesi ekledim. Gemini 3.7'nin doğru tanınma oranı 0.21'den 0.53'e çıktı; bu ciddi bir iyileşmeydi. Ama bütün sisteme eklendiğinde kazanç sadece +0.003 oldu. Leaderboard'da NTL-07 0.737, NTL-08 0.751 aldı.

**İkincisi, bedava veri üretmeye çalıştım.** Forumda "bu yarışmayı daha çok veri üreten kazanır" tartışması vardı. Ben para harcamadan, Google AI Studio'nun ücretsiz API'siyle Gemini modellerine yarışmadakine benzer promptlar gönderip yeni metinler ürettim. Üç sorunla karşılaştım:
- Gemini 3.7'ye gönderdiğim istekler aslında 3.8'e yönlendiriliyordu. Cevaptaki `modelVersion` alanını kaydettiğim için bunu fark ettim. Yani etiketler yanlış olacaktı.
- Ürettiğim metinlerin biçimi yarışma verisinden farklıydı. Örneğin uzun tire kullanımı farklıydı; yarışma metinlerinde satır sonu ve kalın yazı hiç yokken API cevaplarında çok vardı. Forumda başka bir yarışmacı da aynı şeyi ölçmüştü: biçimi uymayan ek veri skoru düşürüyordu.
- Ücretsiz günlük kota çok küçüktü; anlamlı miktarda veri üretmek haftalar sürerdi.

Bu yüzden bu yolu bıraktım. Kodu `gen/gen_gemini.py`, veri kalitesi kontrolü de `local/fidelity_check.py` içinde.

**Üçüncüsü, GLM olabilirlik ajanı.** Açık ağırlıklı bir GLM modelinin bir metne verdiği olasılığı (log-olabilirlik) yeni bir kanıt olarak kullandım. Bu, en güçlü yeni kanıtımdı: +0.042, güven aralığı +0.033 ile +0.051 arası. Ama sonra fark ettim ki public notebook'larda bu aşama zaten vardı; leaderboard için yeni bir kazanç değildi.

---

## Slayt 10: En büyük çevrimdışı kazancım, birleştirme katmanı

Sistemde birçok okuyucu modelin çıktısını tek bir karara birleştiren bir katman var: bir lojistik regresyon. Benim varsayılan ayarım zayıf düzenlileştirmeliydi (C = 0.1). Çıktıları standartlaştırıp çok daha güçlü düzenlileştirme kullandığımda (C = 0.01; bu değer 5 katın 5'inde de seçildi) skor 0.666'dan 0.697'ye çıktı. **+0.031**, güven aralığı +0.018 ile +0.044 arası. Bu, bütün projedeki en büyük çevrimdışı kazancımdı.

Daha karmaşık birleştiriciler de denedim: XGBoost 0.681'de, önce aileyi sonra modeli seçen hiyerarşik birleştirici 0.676'da kaldı. İkisi de basit lojistik regresyondan kötüydü. Kararı parçalara bölmek bilgi kaybettiriyordu.

Burada dürüst olmam gerek: bu kazanç benim kendi değerlendirme aracımdaki bir düzeltmeydi. Public notebook zaten ayarlı bir birleştirici kullandığı için leaderboard'a yeni bir kaldıraç olmadı.

---

## Slayt 11: Colab A100 deneyleri

Ağır deneyleri Google Colab'daki A100 GPU'ya taşıdım; Kaggle'ı sadece gönderim için kullandım.

**Beyaz kutu olabilirlik:** Metni Qwen3'ün 1.7B, 8B ve 14B sürümlerine okuttum ve her token için 20 istatistik çıkardım: olasılık, entropi, sıralama gibi. İlk denemede 14B +0.013 kazanç gösterdi. Ama aynı deneyi üç farklı veri bölmesiyle tekrarladığımda +0.007, +0.005 ve −0.000 çıktı. Yani ilk sonuç kısmen şanslı bir bölmeden geliyordu. Kazanç gerçek ama küçük ve kararsız; 9 saatlik bir notebook'ta bir saat harcamaya değmezdi.

**Çift uzmanları:** Her katta en çok karışan çiftler için ayrı sınıflandırıcılar eğittim. Kazanç +0.006 oldu, ama güven aralığı −0.001 ile +0.012 arası; sıfıra değdiği için kesin sayamadım.

**Okuyucu karışımı ve +0.062 tuzağı:** Bir başka yarışmacının paylaştığı, dört okuyucunun daha önce görmediği metinlerdeki çıktılarıyla bir karışım test ettim. İlk bakışta +0.062 kazanç çıktı; çok heyecanlandım. Sonra fark ettim ki o veri bankasında 18 değil sadece 12 sınıf vardı. Adil karşılaştırma yaptığımda kazancın neredeyse tamamı, sadece sınıf dağılımını öğrenmekten (sınıf önsellerinden) geliyordu. 18 sınıflı gerçek teste taşınmazdı. Bu, dürüst doğrulama kuralımın en çok işe yaradığı andı.

---

## Slayt 12: Bölüm, yaptığım hatalar ve işe yaramayanlar

Şimdi hatalarıma geçiyorum. Her biri bana bir ders bıraktı ve bu dersleri çalışma şeklime ekledim.

---

## Slayt 13: Hatalarım ve aldığım dersler

**GPU kotasını bitirdim.** 14B modelin eğitimi, Kaggle'ın haftalık 30 saatlik GPU hakkını 21 Aralık'ta tüketti. Bu yüzden o sırada daha iyi bir public notebook'u (NTL-18) gönderemedim. Ders: artık her zaman en az 10 saati gönderimler için yedekte tutuyorum.

**İki küçük iyileştirmeyi birleştirdim.** İki ayrı public notebook'ta 0.755 veren iki küçük değişikliği tek notebook'ta birleştirdim; toplanıp daha yüksek skor vereceğini düşündüm. Sonuç 0.746 oldu (NTL-15), ikisinden de düşük. Ders: küçük kazançlar toplanmıyor, bazen birbirini bozuyor. Her seferinde sadece bir değişiklik deniyorum.

**Dizüstü bilgisayarımda ağır GPU işi çalıştırdım.** Yerel GPU'mda bir model testi çalıştırırken bilgisayar 70 °C'ye çıkıp kapandı. Ders: ağır işler artık Colab'da; bilgisayarımda sadece hafif işler.

**Süre sınırını hesaba katmadım.** Kaggle'da bir gönderimin 9 saat içinde bitmesi gerekiyor. NTL-16, NTL-21 ve NTL-23 bu sınırı aşıp skor alamadı. Forumda öğrendim ki Kaggle'ın diski bazen 13 kat yavaşlıyor ve aynı notebook 4 kat uzun sürebiliyor. Ders: artık daha hızlı çalışan, takılırsa kendini koruyan notebook sürümlerini kullanıyorum.

**Sahte bir kazanca az kalsın inanıyordum.** Az önce anlattığım +0.062. Ders: her testi 18 sınıfın hepsinde, adil koşullarda yapmak.

---

## Slayt 14: İşe yarayacağını düşündüm, yaramadı

Bu tabloda, umutlu başladığım ama işe yaramayan fikirleri topluca gösteriyorum:

- **Havuz verisini kaliteye göre filtrelemek:** Temiz verinin daha iyi öğreteceğini düşündüm; rastgele seçimle aynı çıktı.
- **Ücretsiz Gemini API verisi:** Yarışmaya özel taze metin olacaktı; biçim farkı ve küçük kota yüzünden bıraktım.
- **Kendi 4B ve 14B okuyucularım:** Yığına yeni bir göz katacaklarını düşündüm; −0.009 ve −0.007, yani zarar verdiler.
- **İmza ve stil özellikleri:** Her modelin alışkanlıkları var diye düşündüm; güçlü yığında +0.000.
- **Ajan takımı ve yönlendirici:** Doğru yerde doğru uzman fikri; yönlendirici 20 kararın 18'inde "kullanma" dedi.
- **XGBoost ve hiyerarşik birleştirici:** Daha esnek karar verir diye düşündüm; düz lojistik regresyondan kötü çıktı.
- **Üretken Naive Bayes:** Bambaşka türde bir model ekler diye düşündüm; kazanç yok.
- **Okuyucu payını 0.6'ya düşürmek (NTL-22):** Destek modellerine daha çok söz hakkı verir diye düşündüm; skor 0.779'dan 0.774'e düştü. Bu da bana doğru yönün tersi olduğunu, yani payı artırmam gerektiğini gösterdi.

---

## Slayt 15: İşe yarayanlar

Dört şey gerçekten işe yaradı:

1. **Dürüst doğrulama.** Prompt'a göre gruplanmış çapraz doğrulama ve bootstrap güven aralıkları, birkaç sahte kazancı daha leaderboard'a göndermeden yakaladı.
2. **Aynı prompt'un cevaplarını birlikte okumak.** En güçlü yöntem, okuyucu modelin aynı prompt'a verilmiş altı cevabı birlikte okuyup karşılaştırması. Tek bir metne tek başına bakmaktan çok daha iyi çalışıyor; skoru 0.756'dan 0.779'a bu taşıdı.
3. **Doğrulanmış public notebook'u erken göndermek.** Sürümü sabitleyip değiştirmeden kopyalamak ve hızlı davranmak; eşit skorda erken gönderen üstte.
4. **Hesap disiplini.** Fikirleri CPU'da elemek, ağır işi Colab'a taşımak, Kaggle GPU'sunu sadece gönderime ayırmak.

---

## Slayt 16: Şu an ve sonraki adımlar

Hedefim 0.781 ve üstü. Bu skor yaklaşık 227. sıra demek ve gümüş madalya bölgesinde. Şu an 0.780'de 700'den fazla takım var; bu yüzden 0.780 yetmiyor, 0.781 gerekiyor.

**Şimdi:** NTL-24, aynı yöntemin daha hızlı public sürümü; süre sınırına takılmamak için. NTL-25 ise bu hızlı sürüm artı benim deneyim: okuyucu payını 0.8'e çıkarmak. NTL-22'de payı düşürmek skoru düşürmüştü; bu yüzden ters yönü deniyorum. Ayrıca yeni çıkan 0.781'lik public notebook'u NTL-26 olarak sıraya koydum. Bu notebook sınıf dengelemesini güçlendiriyor ve takılmalara karşı koruma ekliyor.

**Sonra:** Okuyucu payını 0.8–0.9 yönünde sürdüreceğim. Ardından, test metinlerini prompt'a göre gruplayan ayarın (group_sim 0.70) gücünü deneyeceğim.

**Final:** Kaggle son değerlendirme için iki gönderim seçmemize izin veriyor. Birini güvenli seçeceğim: doğrulanmış en iyi notebook. Diğeri de kendi eklememle en güçlü sonucu veren sürüm olacak.

Dinlediğiniz için teşekkür ederim. Bütün kodlar, deney kayıtları ve kronolojik yol haritası GitHub'da; sorularınızı alabilirim.
