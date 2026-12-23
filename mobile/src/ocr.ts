// Kamera/galeri goruntusunden kod: OpenCV on isleme, ML Kit satir tespiti, PaddleOCR satir
// tanima, girinti kurma. ML Kit kod sembollerini (= { } _ ") sik kacirdigi icin metni
// PaddleOCR okur; ML Kit'in hic kutu cikarmadigi kisa parcalar (tek harf, tek rakam) kutular
// arasi bosluklarin okunmasiyla bulunur (ocrRows.ts). Paddle basarisiz olursa ML Kit'in kendi
// okumasi yedek aday olarak kalir. Satir duzeni ve aday secimi secilen dile gore yapilir
// (Python disinda Python'a ozgu onarimlar atlanir, gecerlilik prepareCodeFor ile olculur).
import TextRecognition from '@react-native-ml-kit/text-recognition';
import { Paths } from 'expo-file-system';
import { InterpolationFlags, Mat, OpenCV, Size } from 'react-native-fast-opencv';

import { prepareCodeFor, type Lang } from './language';
import { layoutCode, pickBestCode } from './ocrLayout';
import { assembleRows, planRows, regionsOf, type DetectedLine } from './ocrRows';
import { readRegions, type Corners } from './paddle';

const PNG_COMPRESSION = 1;
// Kucuk karakterler (=, _) icin goruntu bu genislige olceklenir.
const TARGET_WIDTH = 2400;

function scaleImage(base64: string): { image: Mat; uri: string } {
  const source = Mat.createFromBase64(base64);
  const width = TARGET_WIDTH;
  const height = Math.round((source.rows * TARGET_WIDTH) / source.cols);
  const image = Mat.create(height, width, 0);
  const size = Size.create(width, height);
  OpenCV.resize(source, image, size, 0, 0, InterpolationFlags.INTER_CUBIC);
  const uri = `${Paths.cache.uri}ocr-${Date.now()}.png`;
  image.saveToFile(uri.replace(/^file:\/\//, ''), 'png', PNG_COMPRESSION);
  source.release();
  size.release();
  return { image, uri };
}

async function detect(uri: string): Promise<DetectedLine[]> {
  const result = await TextRecognition.recognize(uri);
  return result.blocks.flatMap((block) =>
    block.lines.flatMap((line) => {
      if (!line.frame) return [];
      const { left, top, width, height } = line.frame;
      const corners: Corners = line.cornerPoints?.length === 4
        ? line.cornerPoints.map((p) => [p.x, p.y] as [number, number])
        : [
            [left, top],
            [left + width, top],
            [left + width, top + height],
            [left, top + height],
          ];
      return [
        {
          text: line.text,
          left,
          top,
          height,
          width,
          corners,
          words: line.elements.flatMap((word) =>
            word.frame ? [{ text: word.text, left: word.frame.left }] : [],
          ),
        },
      ];
    }),
  );
}

export async function codeFromImage(
  base64: string,
  originalUri: string,
  lang: Lang = 'python',
): Promise<string> {
  const isValid = (code: string) => prepareCodeFor(lang, code).ok;
  let paddleCode = '';
  const candidates: string[] = [];
  try {
    const { image, uri } = scaleImage(base64);
    try {
      const lines = await detect(uri);
      try {
        const plans = planRows(lines);
        const reads = await readRegions(image, regionsOf(plans));
        paddleCode = layoutCode(assembleRows(plans, reads), lang);
      } catch (error) {
        console.warn('PaddleOCR basarisiz, ML Kit metni kullanilacak', error);
      }
      candidates.push(layoutCode(lines, lang));
    } finally {
      image.release();
    }
  } catch (error) {
    console.warn('On isleme basarisiz, orijinal goruntu okunacak', error);
    candidates.push(layoutCode(await detect(originalUri), lang));
  }
  // Paddle sembolleri belirgin dogru okudugu icin onceliklidir; ML Kit yalnizca Paddle sonucu
  // gecersizken gecerli bir kod verirse secilir. Paddle hic calismadiysa en iyi aday alinir.
  if (paddleCode && (isValid(paddleCode) || !candidates.some(isValid))) return paddleCode;
  return pickBestCode(candidates, isValid, lang);
}
