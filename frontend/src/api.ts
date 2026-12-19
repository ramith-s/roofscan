export type Material = "rcc" | "metal" | "asbestos" | "other";

export interface EstateInfo {
  id: string;
  name: string;
  synthetic: boolean;
  description: string;
  bbox: [number, number, number, number];
  has_buildings: boolean;
  has_results: boolean;
  has_model: boolean;
}

export interface RoofProps {
  building_id: string;
  area_m2: number;
  label: Material | null;
  material?: Material | null;
  material_source?: "label" | "model" | "none";
  predicted_material?: Material | null;
  confidence?: number | null;
  low_confidence?: boolean | null;
  height_m?: number | null;
  shade_fraction?: number | null;
  usable_m2?: number | null;
  kwp?: number | null;
  kwp_if_reroofed?: number | null;
  annual_kwh?: number | null;
  flags?: string | null;
}

export interface RoofFeature {
  type: "Feature";
  geometry: GeoJSON.Geometry;
  properties: RoofProps;
}

export interface RoofCollection {
  type: "FeatureCollection";
  features: RoofFeature[];
}

export interface SharingTotals {
  generation_kwh: number;
  consumption_kwh: number;
  self_use_kwh: number;
  shared_kwh: number;
  grid_export_kwh: number;
  grid_import_kwh: number;
  solar_share_of_demand: number | null;
  suppliers: number;
  receivers: number;
}

export interface Summary {
  estate_id: string;
  estate_name: string;
  synthetic: boolean;
  buildings: number;
  labeled: number;
  classified_by_model: number;
  unclassified: number;
  by_material: Record<string, number>;
  roof_area_m2: number;
  usable_area_m2: number;
  total_kwp: number;
  annual_mwh: number | null;
  specific_yield_kwh_per_kwp: number | null;
  specific_yield_source: string | null;
  asbestos_roofs: number;
  extra_kwp_if_asbestos_reroofed: number;
  shaded_roofs: number;
  model: {
    name: string;
    macro_f1: number;
    baseline_macro_f1: number;
    n_labels: number;
    trained_at: string;
  } | null;
  sharing: SharingTotals | null;
}

export interface SharingUnit {
  building_id: string;
  generation_kwh: number;
  consumption_kwh: number;
  gives_kwh: number;
  receives_kwh: number;
  role: "supplier" | "receiver" | "self";
}

export interface SharingPlan {
  totals: SharingTotals;
  units: SharingUnit[];
  flows: { from: string; to: string; kwh_per_year: number }[];
}

export interface Health {
  ok: boolean;
  version: string;
  readonly: boolean;
}

async function getJSON<T>(url: string): Promise<T | null> {
  const res = await fetch(url);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return (await res.json()) as T;
}

async function send<T>(url: string, method: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = `${res.status}`;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* keep status */
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

const base = (id: string) => `/api/estates/${encodeURIComponent(id)}`;

export const api = {
  health: () => getJSON<Health>("/api/health"),
  estates: () => getJSON<EstateInfo[]>("/api/estates"),
  buildings: (id: string) => getJSON<RoofCollection>(`${base(id)}/buildings`),
  summary: (id: string) => getJSON<Summary>(`${base(id)}/summary`),
  sharing: (id: string) => getJSON<SharingPlan>(`${base(id)}/sharing`),
  setLabel: (id: string, building: string, material: Material | null) =>
    send(`${base(id)}/labels/${encodeURIComponent(building)}`, "PUT", { material }),
  train: (id: string) => send<{ summary: Summary }>(`${base(id)}/train`, "POST"),
};
