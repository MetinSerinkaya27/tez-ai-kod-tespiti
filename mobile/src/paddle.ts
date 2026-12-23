// Satir tanima: ML Kit'in buldugu her kutu (ve kutular arasi bosluklar, bkz. ocrRows.ts)
// egikligi duzeltilerek kirpilir ve PaddleOCR (PP-OCRv6 small) ile okunur. 20 gercek telefon fotografi satirinda karakter hatasi %1.2
// (PP-OCRv4 %4.8; ML Kit kod sembollerini belirgin daha cok kaciriyordu).
import { Asset } from 'expo-asset';
import { InferenceSession, Tensor } from 'onnxruntime-react-native';
import {
  BorderTypes,
  DataTypes,
  DecompTypes,
  InterpolationFlags,
  Mat,
  OpenCV,
  Point2f,
  Point2fVector,
  Scalar,
  Size,
} from 'react-native-fast-opencv';

import keys from '../assets/ocr/keys.json';
import { ctcDecodeChars } from './ctc';
import type { ReadChar, ReadRegion } from './ocrRows';

export type Corners = [number, number][];

const HEIGHT = 48;
const MAX_WIDTH = 1600;
// RapidOCR'in tanima girdisi en az 48 x 320.
const MIN_WIDTH = 320;
// ML Kit kutulari harfe sikidir. Paylar iki gercek fotografta telefonun kutulariyla bilgisayarda
// tarandi (dikey 0-0.5, yatay 0.4-1.5): dikey pay hatayi artirdi, yatay pay (satir yuksekligi
// kadar) bastaki/sondaki karakterin (")", '= ""') kesilmesini onledi. Yatay pay artik bolgeyle
// gelir (ocrRows.ts): komsu kutuya tasmasin diye kisilabiliyor.
const VERTICAL_PAD = 0;

let session: Promise<InferenceSession> | null = null;

function loadSession(): Promise<InferenceSession> {
  session ??= (async () => {
    const [asset] = await Asset.loadAsync(require('../assets/ocr/rec.onnx'));
    if (!asset.localUri) throw new Error('OCR modeli bulunamadi.');
    return InferenceSession.create(asset.localUri.replace(/^file:\/\//, ''));
  })();
  return session;
}

// Kose sirasi: sol ust, sag ust, sag alt, sol alt. Satir yonunde sola/saga piksel payi.
function padCorners([tl, tr, br, bl]: Corners, padLeft: number, padRight: number): Corners {
  const pad = (top: [number, number], bottom: [number, number]): [[number, number], [number, number]] => {
    const dx = (bottom[0] - top[0]) * VERTICAL_PAD;
    const dy = (bottom[1] - top[1]) * VERTICAL_PAD;
    return [
      [top[0] - dx, top[1] - dy],
      [bottom[0] + dx, bottom[1] + dy],
    ];
  };
  const [tl2, bl2] = pad(tl, bl);
  const [tr2, br2] = pad(tr, br);
  const length = distance(tl, tr) || 1;
  const ux = (tr[0] - tl[0]) / length;
  const uy = (tr[1] - tl[1]) / length;
  const move = (p: [number, number], d: number): [number, number] => [p[0] + ux * d, p[1] + uy * d];
  return [move(tl2, -padLeft), move(tr2, padRight), move(br2, padRight), move(bl2, -padLeft)];
}

function distance(a: [number, number], b: [number, number]): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

// Bolgeyi dogrudan modelin istedigi boyuta (yukseklik 48) duzleyerek kirpar, CHW float verir.
function lineTensor(image: Mat, region: ReadRegion): { tensor: Tensor; filled: number } {
  const box = padCorners(region.corners, region.padLeft, region.padRight);
  const width = Math.max(distance(box[0], box[1]), distance(box[3], box[2]));
  const height = Math.max(distance(box[0], box[3]), distance(box[1], box[2]));
  const outWidth = Math.max(HEIGHT, Math.min(MAX_WIDTH, Math.ceil((HEIGHT * width) / height)));

  // create(dizi) bu surumde noktalari almiyor; tek tek eklenir.
  const toVector = (points: [number, number][]) => {
    const vector = Point2fVector.create();
    points.forEach(([x, y]) => vector.push(Point2f.create(x, y)));
    return vector;
  };
  const src = toVector(box);
  const dst = toVector([
    [0, 0],
    [outWidth, 0],
    [outWidth, HEIGHT],
    [0, HEIGHT],
  ]);
  const matrix = OpenCV.getPerspectiveTransform(src, dst, DecompTypes.DECOMP_LU);
  // warpPerspective hedefi kaynagin kanal sayisiyla yeniden ayirir.
  const crop = Mat.create(HEIGHT, outWidth, DataTypes.CV_8UC3);
  const size = Size.create(outWidth, HEIGHT);
  const border = Scalar.create(0, 0, 0, 0);
  OpenCV.warpPerspective(
    image,
    crop,
    matrix,
    size,
    InterpolationFlags.INTER_LINEAR,
    BorderTypes.BORDER_REPLICATE,
    border,
  );
  const { buffer, channels } = crop.toBuffer('uint8');
  [src, dst, matrix, crop, size, border].forEach((o) => o.release());

  // Model BGR, (x / 255 - 0.5) / 0.5 ile normalize goruntu bekler. RapidOCR gibi kisa satirlar
  // en az MIN_WIDTH genislige sagdan 0 (normalize uzayda orta gri) ile doldurulur.
  const tensorWidth = Math.max(outWidth, MIN_WIDTH);
  const plane = HEIGHT * tensorWidth;
  const data = new Float32Array(3 * plane);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < outWidth; x++) {
      const pixel = (y * outWidth + x) * channels;
      for (let c = 0; c < 3; c++) {
        data[c * plane + y * tensorWidth + x] = (buffer[pixel + Math.min(c, channels - 1)] / 255 - 0.5) / 0.5;
      }
    }
  }
  // filled: goruntunun tensor genisligindeki payi (gerisi gri dolgu).
  return { tensor: new Tensor('float32', data, [1, 3, HEIGHT, tensorWidth]), filled: outWidth / tensorWidth };
}

// Her bolge icin okunan karakterler; konum (at) bolgenin payli genisligine gore 0-1.
export async function readRegions(image: Mat, regions: ReadRegion[]): Promise<ReadChar[][]> {
  const model = await loadSession();
  const out: ReadChar[][] = [];
  for (const region of regions) {
    const { tensor, filled } = lineTensor(image, region);
    const output = await model.run({ [model.inputNames[0]]: tensor });
    const probs = output[model.outputNames[0]];
    const [, steps, classes] = probs.dims as number[];
    out.push(
      ctcDecodeChars(probs.data as Float32Array, steps, classes, keys).map((c) => ({
        ch: c.ch,
        conf: c.conf,
        at: Math.min(1, c.step / filled),
      })),
    );
  }
  return out;
}
