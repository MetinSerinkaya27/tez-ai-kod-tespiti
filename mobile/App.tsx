import * as ImagePicker from 'expo-image-picker';
import { StatusBar } from 'expo-status-bar';
import { useState } from 'react';
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';

import { decide, type Karar, predict, threshold } from './src/detector';
import { LANG_LABEL, LANGS, type Lang, prepareCodeFor } from './src/language';
import { explainLines, type LineScore } from './src/lineLime';
import { codeFromImage } from './src/ocr';
import { suspiciousLines } from './src/ocrLayout';
import { ORNEKLER } from './src/ornekler';
import { type StilReferans, type StilSatiri, styleProfile } from './src/stylometry';
import stilVerisi from './assets/stil/referans.json';

const STIL_REFERANS = stilVerisi as unknown as StilReferans;

type Sonuc = {
  karar: Karar;
  olasilik: number;
  sureMs: number;
  uyarilar: string[];
  kod: string;
  dil: Lang;
  // Stil profili referans degerleri yalnizca Python egitim verisinden; diger dillerde null.
  stil: StilSatiri[] | null;
};

const KARAR_METNI: Record<Karar, { baslik: string; renk: string; zemin: string }> = {
  ai: { baslik: 'AI yazmış olabilir', renk: '#b91c1c', zemin: '#fee2e2' },
  insan: { baslik: 'İnsan yazmış olabilir', renk: '#15803d', zemin: '#dcfce7' },
  belirsiz: { baslik: 'Emin değil', renk: '#a16207', zemin: '#fef9c3' },
};

// Tez raporu Sekil 5: dusuk mavi, orta sari, yuksek kirmizi.
const SATIR_RENGI: Record<LineScore['level'], string | undefined> = {
  yok: undefined,
  dusuk: '#bfdbfe',
  orta: '#fde68a',
  yuksek: '#fca5a5',
};

// Test kumesinden gercek bir cift; demodaki orneklerle ayni (pair_id b6a25170fd12).
const ORNEK_INSAN = `def pid_exists(pid):
    if pid < 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError as exc:
        logging.debug("No process[%s]: %s", exc.errno, exc)
        return exc.errno == errno.EPERM
    else:
        p = psutil.Process(pid)
        return p.status != psutil.STATUS_ZOMBIE
`;

const ORNEK_AI = `def pid_exists(pid):
    if pid < 0:
        raise ValueError("Negative PIDs are not valid")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    else:
        return True
`;

// Python ornekleri yukarida; diger diller DroidCollection test bolumunden (src/ornekler.ts).
const ORNEK: Record<Lang, { ai: string; insan: string }> = {
  python: { ai: ORNEK_AI, insan: ORNEK_INSAN },
  ...ORNEKLER,
};

const YER_TUTUCU: Record<Lang, string> = {
  python: 'def fonksiyon(...):',
  java: 'public int metot(...) {',
  javascript: 'function fonksiyon(...) {',
  cpp: 'int fonksiyon(...) {',
};

function Oran({ prob }: { prob: number }) {
  return (
    <View style={styles.oranKutu}>
      <View style={[styles.oranDolu, { width: `${prob * 100}%` }]} />
      <View style={[styles.oranEsik, { left: `${threshold * 100}%` }]} />
    </View>
  );
}

const YON_METNI: Record<StilSatiri['yon'], { metin: string; renk: string; zemin: string }> = {
  insan: { metin: 'insana yakın', renk: '#15803d', zemin: '#dcfce7' },
  ai: { metin: 'yapay zekaya yakın', renk: '#b91c1c', zemin: '#fee2e2' },
  notr: { metin: 'nötr', renk: '#475569', zemin: '#f1f5f9' },
};
const INSAN_RENGI = '#16a34a';
const AI_RENGI = '#dc2626';

function stilDeger(tur: StilSatiri['tur'], v: number): string {
  if (tur === 'ikili') return v > 0 ? 'var' : 'yok';
  if (tur === 'oran') return `%${Math.round(v * 100)}`;
  if (tur === 'ondalik') return v.toFixed(1);
  return String(Math.round(v));
}

// Sayisal ozellik cubugu: insan ve AI medyanlari cizgi, bu kodun degeri nokta.
function StilCubugu({ s }: { s: StilSatiri }) {
  const alt = Math.min(s.insan.q25, s.ai.q25);
  const ust = Math.max(s.insan.q75, s.ai.q75);
  const yer = (v: number): `${number}%` =>
    ust > alt ? `${Math.min(1, Math.max(0, (v - alt) / (ust - alt))) * 92 + 4}%` : '50%';
  return (
    <View style={styles.stilCubuk}>
      <View style={[styles.stilCizgi, { left: yer(s.insan.medyan), backgroundColor: INSAN_RENGI }]} />
      <View style={[styles.stilCizgi, { left: yer(s.ai.medyan), backgroundColor: AI_RENGI }]} />
      <View style={[styles.stilNokta, { left: yer(s.deger) }]} />
    </View>
  );
}

function StilProfili({ satirlar }: { satirlar: StilSatiri[] }) {
  const insanSayisi = satirlar.filter((s) => s.yon === 'insan').length;
  const aiSayisi = satirlar.filter((s) => s.yon === 'ai').length;
  return (
    <View style={styles.kart}>
      <Text style={styles.kartBaslik}>Stil profili</Text>
      <Text style={styles.ipucu}>
        {satirlar.length} üslup özelliğinden {insanSayisi} tanesi insan kodlarına, {aiSayisi}{' '}
        tanesi AI kodlarına daha çok benziyor. Karşılaştırma eğitim verisindeki{' '}
        {STIL_REFERANS.n_insan} insan ve {STIL_REFERANS.n_ai} AI fonksiyonunun tipik (medyan)
        değerleriyle yapılır. Ölçüm, yorumlar ve docstring silindikten sonra yapılır.
      </Text>
      <View style={styles.stilLejant}>
        <View style={[styles.stilLejantIsaret, { backgroundColor: INSAN_RENGI }]} />
        <Text style={styles.stilKucuk}>tipik insan</Text>
        <View style={[styles.stilLejantIsaret, { backgroundColor: AI_RENGI }]} />
        <Text style={styles.stilKucuk}>tipik AI</Text>
        <View style={styles.stilLejantNokta} />
        <Text style={styles.stilKucuk}>bu kod</Text>
      </View>
      {satirlar.map((s) => {
        const yon = YON_METNI[s.yon];
        return (
          <View key={s.ad} style={styles.stilSatir}>
            <View style={styles.stilUst}>
              <Text style={styles.stilEtiket}>{s.etiket}</Text>
              <Text style={[styles.stilYon, { color: yon.renk, backgroundColor: yon.zemin }]}>
                {yon.metin}
              </Text>
            </View>
            {s.tur === 'ikili' ? (
              <Text style={styles.stilKucuk}>
                Bu kod: {stilDeger(s.tur, s.deger)} · görülme oranı: insan %
                {Math.round(s.insan.var_payi * 100)}, AI %{Math.round(s.ai.var_payi * 100)}
              </Text>
            ) : (
              <>
                <Text style={styles.stilKucuk}>
                  Bu kod: {stilDeger(s.tur, s.deger)} · tipik insan:{' '}
                  {stilDeger(s.tur, s.insan.medyan)} · tipik AI: {stilDeger(s.tur, s.ai.medyan)}
                </Text>
                <StilCubugu s={s} />
              </>
            )}
          </View>
        );
      })}
      <Text style={styles.ipucu}>
        Not: Bu profil betimleyici stilometridir, modelin kararının iç nedeni değildir; modelin
        kendi açıklaması satır ısı haritasıdır. Özelliklerin her biri tek başına zayıf ayırt
        edicidir, bu yüzden tablo tek başına hüküm için kullanılmamalıdır.
      </Text>
    </View>
  );
}

function IsiHaritasi({
  satirlar,
  ornek,
  dil,
}: {
  satirlar: LineScore[];
  ornek: number;
  dil: Lang;
}) {
  return (
    <View style={styles.kart}>
      <Text style={styles.kartBaslik}>Satır bazlı ısı haritası (LIME)</Text>
      <Text style={styles.ipucu}>
        Kırmızı satırlar AI kararına en çok etki edenler, sarı orta, mavi düşük etkili.{' '}
        {ornek} deneme yapıldı.{' '}
        {dil === 'python' ? 'Docstring ve yorumlar modele girmez.' : 'Yorumlar modele girmez.'}
      </Text>
      <ScrollView horizontal>
        <View>
          {satirlar.map((s, i) => (
            <Text
              key={i}
              style={[styles.isiSatir, { backgroundColor: SATIR_RENGI[s.level] }]}
            >
              {s.line || ' '}
            </Text>
          ))}
        </View>
      </ScrollView>
    </View>
  );
}

export default function App() {
  const [dil, setDil] = useState<Lang>('python');
  const [kod, setKod] = useState('');
  const [sonuc, setSonuc] = useState<Sonuc | null>(null);
  const [harita, setHarita] = useState<{ satirlar: LineScore[]; ornek: number } | null>(null);
  const [hata, setHata] = useState('');
  const [bilgi, setBilgi] = useState('');
  const [bekliyor, setBekliyor] = useState(false);
  const [ilerleme, setIlerleme] = useState<[number, number] | null>(null);

  function temizle() {
    setSonuc(null);
    setHarita(null);
    setHata('');
    setBilgi('');
  }

  function kodDegisti(yeni: string) {
    setKod(yeni);
    temizle();
  }

  function dilDegisti(yeni: Lang) {
    if (yeni === dil) return;
    setDil(yeni);
    temizle();
  }

  async function gorselAl(kaynak: 'kamera' | 'galeri') {
    temizle();
    try {
      const izin =
        kaynak === 'kamera'
          ? await ImagePicker.requestCameraPermissionsAsync()
          : await ImagePicker.requestMediaLibraryPermissionsAsync();
      if (!izin.granted) {
        setHata('Devam etmek için izin vermelisin.');
        return;
      }
      const secenek: ImagePicker.ImagePickerOptions = {
        base64: true,
        quality: 1,
        allowsEditing: true,
      };
      const secim =
        kaynak === 'kamera'
          ? await ImagePicker.launchCameraAsync(secenek)
          : await ImagePicker.launchImageLibraryAsync(secenek);
      const gorsel = secim.assets?.[0];
      if (secim.canceled || !gorsel?.base64) return;
      setBekliyor(true);
      const okunan = await codeFromImage(gorsel.base64, gorsel.uri, dil);
      if (!okunan.trim()) {
        setHata('Görüntüde metin bulunamadı.');
        return;
      }
      setKod(okunan);
      setBilgi('Kod görüntüden okundu. Analizden önce kontrol edip düzeltebilirsin.');
    } catch (e) {
      setHata(e instanceof Error ? e.message : 'Görüntü okunamadı.');
    } finally {
      setBekliyor(false);
    }
  }

  async function analizEt() {
    temizle();
    const hazir = prepareCodeFor(dil, kod);
    if (!hazir.ok) {
      const supheli = suspiciousLines(kod, dil);
      const satirlar = kod.split('\n');
      const liste = supheli.map((n) => `${n}: ${(satirlar[n - 1] ?? '').trim()}`).join('\n');
      setHata(
        supheli.length > 0
          ? `${hazir.error}\n\nKontrol edilmesi gereken satırlar:\n${liste}`
          : hazir.error,
      );
      return;
    }
    setBekliyor(true);
    try {
      const baslangic = Date.now();
      const olasilik = await predict(hazir.code);
      setSonuc({
        karar: decide(olasilik),
        olasilik,
        sureMs: Date.now() - baslangic,
        uyarilar: hazir.notes,
        kod: hazir.code,
        dil,
        stil: dil === 'python' ? styleProfile(hazir.code, STIL_REFERANS) : null,
      });
    } catch (e) {
      setHata(e instanceof Error ? e.message : 'Analiz başarısız oldu.');
    } finally {
      setBekliyor(false);
    }
  }

  async function haritaCiz() {
    if (!sonuc) return;
    setHata('');
    setIlerleme([0, 1]);
    try {
      const sonucHarita = await explainLines(sonuc.kod, predict, (bitti, toplam) =>
        setIlerleme([bitti, toplam]),
      );
      setHarita({ satirlar: sonucHarita.lines, ornek: sonucHarita.samples });
    } catch (e) {
      setHata(e instanceof Error ? e.message : 'Açıklama üretilemedi.');
    } finally {
      setIlerleme(null);
    }
  }

  const gorunum = sonuc ? KARAR_METNI[sonuc.karar] : null;
  const mesgul = bekliyor || ilerleme !== null;

  return (
    <KeyboardAvoidingView
      style={styles.ekran}
      behavior={Platform.OS === 'ios' ? 'padding' : undefined}
    >
      <StatusBar style="auto" />
      <ScrollView contentContainerStyle={styles.icerik} keyboardShouldPersistTaps="handled">
        <Text style={styles.baslik}>AI Kod Tespiti</Text>
        <Text style={styles.altBaslik}>
          Bir Python, Java, JavaScript ya da C++ kodunun yapay zeka tarafından yazılıp
          yazılmadığını tahmin eder ve kararını açıklar. Her şey telefonda çalışır, kodun hiçbir yere gönderilmez.
        </Text>

        <View style={styles.girisSatiri}>
          <Pressable
            style={[styles.ikincilButon, styles.esit, mesgul && styles.pasif]}
            disabled={mesgul}
            onPress={() => gorselAl('kamera')}
          >
            <Text style={styles.ikincilYazi}>Kamerayla tara</Text>
          </Pressable>
          <Pressable
            style={[styles.ikincilButon, styles.esit, mesgul && styles.pasif]}
            disabled={mesgul}
            onPress={() => gorselAl('galeri')}
          >
            <Text style={styles.ikincilYazi}>Galeriden seç</Text>
          </Pressable>
        </View>

        <View style={styles.dilSatiri}>
          {LANGS.map((d) => (
            <Pressable
              key={d}
              style={[styles.dilButon, d === dil && styles.dilSecili, mesgul && styles.pasif]}
              disabled={mesgul}
              onPress={() => dilDegisti(d)}
            >
              <Text style={[styles.dilYazi, d === dil && styles.dilYaziSecili]}>{LANG_LABEL[d]}</Text>
            </Pressable>
          ))}
        </View>

        <View style={styles.kodBaslik}>
          <Text style={styles.etiket}>
            {dil === 'python' ? 'Python fonksiyonu' : `${LANG_LABEL[dil]} kodu`}
          </Text>
          <View style={styles.ornekler}>
            <Pressable onPress={() => kodDegisti(ORNEK[dil].ai)}>
              <Text style={styles.ornek}>AI örneği</Text>
            </Pressable>
            <Pressable onPress={() => kodDegisti(ORNEK[dil].insan)}>
              <Text style={styles.ornek}>İnsan örneği</Text>
            </Pressable>
          </View>
        </View>
        <TextInput
          style={styles.kod}
          value={kod}
          onChangeText={kodDegisti}
          placeholder={YER_TUTUCU[dil]}
          placeholderTextColor="#64748b"
          multiline
          autoCapitalize="none"
          autoCorrect={false}
          spellCheck={false}
          textAlignVertical="top"
        />
        {bilgi !== '' && <Text style={styles.uyari}>{bilgi}</Text>}

        <Pressable
          style={[styles.buton, (mesgul || !kod.trim()) && styles.pasif]}
          disabled={mesgul || !kod.trim()}
          onPress={analizEt}
        >
          {bekliyor ? (
            <ActivityIndicator color="#fff" />
          ) : (
            <Text style={styles.butonYazi}>Analiz et</Text>
          )}
        </Pressable>

        {hata !== '' && <Text style={styles.hata}>{hata}</Text>}

        {sonuc && gorunum && (
          <>
            <View style={[styles.kart, { backgroundColor: gorunum.zemin }]}>
              <Text style={[styles.karar, { color: gorunum.renk }]}>{gorunum.baslik}</Text>
              <Text style={styles.olasilik}>AI olasılığı: %{Math.round(sonuc.olasilik * 100)}</Text>
              <Oran prob={sonuc.olasilik} />
              <Text style={styles.ipucu}>
                Çizgi karar eşiğini gösterir (%{Math.round(threshold * 100)}). Sonuç bir tahmindir,
                kesin hüküm değildir. Süre: {(sonuc.sureMs / 1000).toFixed(1)} sn.
              </Text>
            </View>

            {sonuc.uyarilar.map((u) => (
              <Text key={u} style={styles.uyari}>
                {u}
              </Text>
            ))}

            {harita ? (
              <IsiHaritasi satirlar={harita.satirlar} ornek={harita.ornek} dil={sonuc.dil} />
            ) : (
              <Pressable
                style={[styles.ikincilButon, mesgul && styles.pasif]}
                disabled={mesgul}
                onPress={haritaCiz}
              >
                {ilerleme ? (
                  <Text style={styles.ikincilYazi}>
                    Hesaplanıyor: {ilerleme[0]} / {ilerleme[1]}
                  </Text>
                ) : (
                  <Text style={styles.ikincilYazi}>Isı haritasını göster</Text>
                )}
              </Pressable>
            )}

            {sonuc.stil ? (
              <StilProfili satirlar={sonuc.stil} />
            ) : (
              <Text style={styles.ipucu}>
                Stil profili yalnızca Python için hazır; referans değerleri Python eğitim verisinden
                hesaplandı.
              </Text>
            )}
          </>
        )}
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const KOD_YAZI = Platform.OS === 'ios' ? 'Menlo' : 'monospace';

const styles = StyleSheet.create({
  ekran: { flex: 1, backgroundColor: '#f8fafc', paddingTop: 44 },
  icerik: { padding: 16, paddingTop: 12, paddingBottom: 120, gap: 10 },
  baslik: { fontSize: 26, fontWeight: '700', color: '#0f172a' },
  altBaslik: { fontSize: 14, lineHeight: 20, color: '#475569', marginBottom: 6 },
  girisSatiri: { flexDirection: 'row', gap: 10 },
  esit: { flex: 1 },
  etiket: { fontSize: 13, fontWeight: '600', color: '#334155' },
  kodBaslik: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginTop: 6,
  },
  ornekler: { flexDirection: 'row', gap: 14 },
  dilSatiri: { flexDirection: 'row', gap: 8, flexWrap: 'wrap', marginTop: 6 },
  dilButon: {
    borderWidth: 1,
    borderColor: '#cbd5e1',
    borderRadius: 16,
    paddingHorizontal: 12,
    paddingVertical: 6,
    backgroundColor: '#fff',
  },
  dilSecili: { borderColor: '#1d4ed8', backgroundColor: '#1d4ed8' },
  dilYazi: { fontSize: 13, color: '#334155', fontWeight: '600' },
  dilYaziSecili: { color: '#fff' },
  ornek: { fontSize: 13, color: '#1d4ed8', paddingVertical: 4 },
  kod: {
    backgroundColor: '#0f172a',
    color: '#e2e8f0',
    borderRadius: 8,
    padding: 12,
    minHeight: 200,
    maxHeight: 340,
    fontFamily: KOD_YAZI,
    fontSize: 12,
  },
  buton: {
    backgroundColor: '#1d4ed8',
    borderRadius: 8,
    alignItems: 'center',
    paddingVertical: 14,
    marginTop: 4,
  },
  pasif: { opacity: 0.5 },
  butonYazi: { color: '#fff', fontSize: 16, fontWeight: '600' },
  ikincilButon: {
    borderWidth: 1,
    borderColor: '#1d4ed8',
    borderRadius: 8,
    alignItems: 'center',
    paddingVertical: 12,
  },
  ikincilYazi: { color: '#1d4ed8', fontSize: 15, fontWeight: '600' },
  hata: { color: '#b91c1c', fontSize: 14, lineHeight: 20 },
  uyari: { color: '#92400e', fontSize: 13, lineHeight: 19 },
  kart: { backgroundColor: '#fff', borderRadius: 10, padding: 14, gap: 8 },
  kartBaslik: { fontSize: 15, fontWeight: '600', color: '#0f172a' },
  karar: { fontSize: 22, fontWeight: '700' },
  olasilik: { fontSize: 15, color: '#334155' },
  ipucu: { fontSize: 12, lineHeight: 17, color: '#64748b' },
  oranKutu: {
    height: 10,
    borderRadius: 5,
    backgroundColor: '#ffffffaa',
    overflow: 'hidden',
  },
  oranDolu: { height: '100%', backgroundColor: '#475569' },
  oranEsik: { position: 'absolute', top: 0, bottom: 0, width: 2, backgroundColor: '#0f172a' },
  stilSatir: { gap: 4, paddingTop: 8, borderTopWidth: 1, borderTopColor: '#e2e8f0' },
  stilUst: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', gap: 8 },
  stilEtiket: { flex: 1, fontSize: 13, fontWeight: '600', color: '#334155' },
  stilYon: {
    fontSize: 11,
    fontWeight: '600',
    paddingHorizontal: 8,
    paddingVertical: 2,
    borderRadius: 10,
    overflow: 'hidden',
  },
  stilKucuk: { fontSize: 12, lineHeight: 17, color: '#475569' },
  stilCubuk: { height: 14, borderRadius: 7, backgroundColor: '#f1f5f9', marginTop: 2 },
  stilCizgi: {
    position: 'absolute',
    top: 1,
    bottom: 1,
    width: 3,
    marginLeft: -1.5,
    borderRadius: 1,
  },
  stilNokta: {
    position: 'absolute',
    top: 2,
    width: 10,
    height: 10,
    marginLeft: -5,
    borderRadius: 5,
    backgroundColor: '#0f172a',
  },
  stilLejant: { flexDirection: 'row', alignItems: 'center', gap: 6, flexWrap: 'wrap' },
  stilLejantIsaret: { width: 3, height: 12, borderRadius: 1 },
  stilLejantNokta: { width: 10, height: 10, borderRadius: 5, backgroundColor: '#0f172a' },
  isiSatir: { fontFamily: KOD_YAZI, fontSize: 12, lineHeight: 19, color: '#0f172a', minWidth: 320 },
});
