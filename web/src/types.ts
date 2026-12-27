export type TabId =
  | "txt2img"
  | "img2img"
  | "gallery"
  | "upscale"
  | "inspector"
  | "settings";

export interface EngineStatus {
  gpu_name: string;
  vram_allocated_gb: number;
  vram_total_gb: number;
  model_name: string;
  checkpoint: string;
  shorthash: string;
  vae: string;
  vae_shorthash: string;
  loaded: boolean;
  prediction_type?: string;
  detected_prediction_type?: string;
  preset_id: string;
  rng_preset_id?: string;
  engine_flags: string[];
  supports_fp8_linear?: boolean;
  supports_mxfp8?: boolean;
  supports_sage_int8?: boolean;
}

export interface PresetSpec {
  id: string;
  label: string;
  subtitle: string;
}

export interface BootstrapData {
  status: EngineStatus;
  presets: PresetSpec[];
  checkpoints: string[];
  vaes: string[];
  loras: string[];
  samplers: string[];
  schedulers: string[];
  upscalers: string[];
  pixel_upscalers: string[];
  browser_sources: string[];
  options: Record<string, any>;
}

export interface GeneratedItem {
  url: string;
  thumb_url: string;
  path: string;
  filename: string;
  seed: number;
  infotext: string;
  width: number;
  height: number;
}

export interface GenerationResponse {
  items: GeneratedItem[];
  elapsed_sec: number;
  done_steps?: number;
  timings_ms: Record<string, number>;
  status: EngineStatus;
}

export interface ProgressState {
  busy: boolean;
  job_id: number;
  progress: number;
  sampling_step: number;
  sampling_steps: number;
  job: string;
  stop_after_current?: boolean;
  interrupted: boolean;
  preview_url: string | null;
  completed_images: number;
  total_images: number;
  new_items: GeneratedItem[];
}

export interface GalleryItem {
  path: string;
  filename: string;
  url: string;
  thumb_url: string;
  size_kb: number;
  infotext: string;
  parsed: Record<string, any>;
}

export interface GalleryResponse {
  items: GalleryItem[];
  summary: string;
  page: number;
  total_pages: number;
  source: string;
}

export interface Txt2ImgState {
  prompt: string;
  negative_prompt: string;
  steps: number;
  sampler_name: string;
  scheduler: string;
  cfg_scale: number;
  cfg_rescale: number;
  seed: number;
  subseed: number;
  subseed_strength: number;
  width: number;
  height: number;
  batch_count: number;
  batch_size: number;
  clip_skip: number;
  enable_hr: boolean;
  hr_scale: number;
  hr_upscaler: string;
  hr_second_pass_steps: number;
  hr_resize_x: number;
  hr_resize_y: number;
  denoising_strength: number;
}

export interface Img2ImgState {
  mode: "img2img" | "inpaint" | "inpaint_sketch";
  maskSourceMode: "sketch" | "upload";
  init_image: string | null;
  init_path: string | null;
  mask_image: string | null;
  sketch_image: string | null;
  sketch_alpha: number;
  sketch_inpaint_only: boolean;
  mask_blur: number;
  inpaint_mask_invert: boolean;
  inpainting_fill: number;
  inpaint_full_res: boolean;
  inpaint_full_res_padding: number;
  inpaint_region_cache: boolean;
  resize_mode: number;
  prompt: string;
  negative_prompt: string;
  steps: number;
  sampler_name: string;
  scheduler: string;
  cfg_scale: number;
  cfg_rescale: number;
  denoising_strength: number;
  seed: number;
  subseed: number;
  subseed_strength: number;
  width: number;
  height: number;
  batch_count: number;
  batch_size: number;
  clip_skip: number;
}
