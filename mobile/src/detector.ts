// Cihaz uzerinde cikarim: internet gerekmez, kod telefondan cikmaz.
import { Asset } from 'expo-asset';
import { InferenceSession, Tensor } from 'onnxruntime-react-native';

import config from '../assets/model/config.json';
import tokenizerData from '../assets/model/tokenizer.json';
import { createTokenizer } from './tokenizer';

export type Karar = 'ai' | 'insan' | 'belirsiz';

// Demo ile ayni: esige bu kadar yakin sonuclar "Emin degil" sayilir.
const UNCERTAIN_MARGIN = 0.05;

const tokenizer = createTokenizer(tokenizerData, config);
let session: Promise<InferenceSession> | null = null;

function loadSession(): Promise<InferenceSession> {
  session ??= (async () => {
    const [asset] = await Asset.loadAsync(require('../assets/model/model.onnx'));
    if (!asset.localUri) throw new Error('Model dosyasi bulunamadi.');
    return InferenceSession.create(asset.localUri.replace(/^file:\/\//, ''));
  })();
  return session;
}

export const threshold = config.threshold;

export async function predict(code: string): Promise<number> {
  const model = await loadSession();
  const ids = tokenizer.encode(code);
  const shape = [1, ids.length];
  const outputs = await model.run({
    input_ids: new Tensor('int64', BigInt64Array.from(ids, (id) => BigInt(id)), shape),
    attention_mask: new Tensor('int64', new BigInt64Array(ids.length).fill(1n), shape),
  });
  const logits = outputs.logits.data as Float32Array;
  const margin = logits[1] - logits[0];
  return 1 / (1 + Math.exp(-(margin / config.temperature + config.calibBias)));
}

export function decide(prob: number): Karar {
  if (Math.abs(prob - threshold) <= UNCERTAIN_MARGIN) return 'belirsiz';
  return prob >= threshold ? 'ai' : 'insan';
}
