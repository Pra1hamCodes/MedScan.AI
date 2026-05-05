// Flask /api/predict response shape (matches server.py:_run_ensemble).
export interface MemberPrediction {
  key: string;
  project: string;
  image_size: number;
  predicted_class: string;
  confidence: number;
  weight: number;
  gradcam?: { data_uri: string; conv_layer: string };
}

export interface TopK {
  class: string;
  score: number;
}

export interface PredictResponse {
  strategy: string;
  mode?: string;
  members: MemberPrediction[];
  top_k: TopK[];
  final_class: string;
  final_confidence: number;
  num_classes: number;
}

export interface ApiInfo {
  num_classes: number;
  class_names: string[];
  available_members: Array<{
    key: string;
    project: string;
    image_size: number;
    weight: number;
    loaded: boolean;
    failed: boolean;
  }>;
}

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:5000';

export type Strategy = 'soft' | 'weighted' | 'hard';

/** Predict using a sample image already on the Flask server (no upload). */
export async function predictSample(
  sample: string,
  strategy: Strategy = 'soft',
  gradcam = false,
  signal?: AbortSignal,
): Promise<PredictResponse> {
  const url = new URL(`${API_BASE}/api/predict`);
  url.searchParams.set('sample', sample);
  url.searchParams.set('strategy', strategy);
  url.searchParams.set('mode', 'fast');
  if (gradcam) url.searchParams.set('gradcam', 'on');
  const res = await fetch(url.toString(), { signal });
  if (!res.ok) throw new Error(`predict failed: ${res.status}`);
  return res.json();
}

/** Upload a file via the patched POST /api/predict endpoint. */
export async function predictFile(
  file: File,
  strategy: Strategy = 'soft',
  gradcam = false,
  signal?: AbortSignal,
): Promise<PredictResponse> {
  const form = new FormData();
  form.append('image', file);
  form.append('strategy', strategy);
  form.append('mode', 'fast');
  if (gradcam) form.append('gradcam', 'on');
  const res = await fetch(`${API_BASE}/api/predict`, {
    method: 'POST',
    body: form,
    signal,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`predict failed: ${res.status} ${text}`);
  }
  return res.json();
}

export async function getApiInfo(signal?: AbortSignal): Promise<ApiInfo> {
  const res = await fetch(`${API_BASE}/api/info`, { signal });
  if (!res.ok) throw new Error(`info failed: ${res.status}`);
  return res.json();
}
