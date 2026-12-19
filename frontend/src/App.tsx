import { useCallback, useEffect, useMemo, useState } from "react";
import type L from "leaflet";
import MapView, { type Basemap } from "./MapView";
import {
  api,
  type EstateInfo,
  type Material,
  type RoofCollection,
  type RoofFeature,
  type SharingPlan,
  type Summary,
} from "./api";

type Mode = "material" | "capacity" | "sharing";

const MATERIALS: Material[] = ["metal", "rcc", "asbestos", "other"];
const MATERIAL_NAME: Record<Material, string> = {
  metal: "Metal sheet",
  rcc: "RCC concrete",
  asbestos: "Asbestos sheet",
  other: "Tiles or other",
};
const MATERIAL_KEY: Record<string, Material> = { m: "metal", r: "rcc", a: "asbestos", o: "other" };
const MATERIAL_FILL: Record<Material, string> = {
  metal: "#4c7ba5",
  rcc: "#b39b78",
  asbestos: "url(#hazard)",
  other: "#9a4030",
};
const ASSUMPTION: Record<Material, string> = {
  metal: "75% usable, panels flush on the sheets",
  rcc: "60% usable, after tanks, stairs and row spacing",
  asbestos: "Not counted until the roof is replaced",
  other: "50% usable, conservative",
};
const CAPACITY_BINS: { max: number; fill: string; text: string }[] = [
  { max: 0, fill: "#dfe3de", text: "None" },
  { max: 10, fill: "#f8e6a6", text: "Up to 10 kW" },
  { max: 50, fill: "#f0c44c", text: "10 to 50 kW" },
  { max: 100, fill: "#d39522", text: "50 to 100 kW" },
  { max: Infinity, fill: "#93600f", text: "More than 100 kW" },
];
const ROLE_FILL = { supplier: "#2e7a57", receiver: "#8da4b1", self: "#d5dbd4" } as const;
const ROLE_TEXT = {
  supplier: "Has spare solar for neighbours",
  receiver: "Needs more than its roof makes",
  self: "Roughly covers itself",
} as const;

const INK = "#22302f";
const num = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });
const num1 = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 1 });

function power(kw: number): string {
  return kw >= 1000 ? `${num1.format(kw / 1000)}\u00a0MW` : `${num.format(kw)}\u00a0kW`;
}

function effectiveMaterial(p: RoofFeature["properties"], label: Material | null | undefined) {
  if (label !== undefined) return label ?? (p.predicted_material ?? null);
  return p.material ?? null;
}

export default function App() {
  const [estates, setEstates] = useState<EstateInfo[]>([]);
  const [estateId, setEstateId] = useState<string | null>(null);
  const [roofs, setRoofs] = useState<RoofCollection | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [sharing, setSharing] = useState<SharingPlan | null>(null);
  const [readonly, setReadonly] = useState(true);
  const [mode, setMode] = useState<Mode>("material");
  const [basemap, setBasemap] = useState<Basemap>("none");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [labeling, setLabeling] = useState(false);
  const [edits, setEdits] = useState<Record<string, Material | null>>({});
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  const estate = estates.find((e) => e.id === estateId) ?? null;

  useEffect(() => {
    api.health().then((h) => setReadonly(h?.readonly ?? true)).catch(() => setReadonly(true));
    api
      .estates()
      .then((list) => {
        const usable = (list ?? []).filter((e) => e.has_buildings);
        setEstates(usable);
        const first = usable.find((e) => !e.synthetic) ?? usable[0];
        setEstateId(first?.id ?? null);
      })
      .catch((e) => setNotice(`Could not reach the RoofScan server: ${e.message}`));
  }, []);

  const load = useCallback(async (id: string) => {
    const [r, s, sh] = await Promise.all([api.buildings(id), api.summary(id), api.sharing(id)]);
    setRoofs(r);
    setSummary(s);
    setSharing(sh);
  }, []);

  useEffect(() => {
    if (!estateId) return;
    setSelectedId(null);
    setEdits({});
    setRoofs(null);
    const info = estates.find((e) => e.id === estateId);
    setBasemap(info?.synthetic ? "none" : "streets");
    load(estateId).catch((e) => setNotice(e.message));
  }, [estateId, estates, load]);

  const byId = useMemo(() => {
    const m = new Map<string, RoofFeature>();
    roofs?.features.forEach((f) => m.set(f.properties.building_id, f));
    return m;
  }, [roofs]);

  const roles = useMemo(() => {
    const m = new Map<string, SharingPlan["units"][number]>();
    sharing?.units.forEach((u) => m.set(u.building_id, u));
    return m;
  }, [sharing]);

  const labelOf = useCallback(
    (f: RoofFeature): Material | null =>
      f.properties.building_id in edits ? edits[f.properties.building_id] : f.properties.label,
    [edits],
  );

  const styleFor = useCallback(
    (f: RoofFeature): L.PathOptions => {
      const p = f.properties;
      const id = p.building_id;
      const label = labelOf(f);
      const mat = id in edits ? effectiveMaterial(p, edits[id]) : (p.material ?? p.label ?? null);
      const selected = id === selectedId;
      const base: L.PathOptions = {
        color: INK,
        weight: selected ? 3 : label ? 1.6 : 0.8,
        opacity: selected ? 1 : 0.7,
        fillOpacity: 0.88,
        dashArray: p.low_confidence && !label ? "3 3" : undefined,
      };
      if (mode === "material") {
        if (!mat) return { ...base, fillOpacity: 0, dashArray: "3 3" };
        return { ...base, fillColor: MATERIAL_FILL[mat] };
      }
      if (mode === "capacity") {
        if (mat === "asbestos") return { ...base, fillColor: MATERIAL_FILL.asbestos };
        const kw = p.kwp ?? 0;
        const bin = CAPACITY_BINS.find((b) => kw <= b.max) ?? CAPACITY_BINS[0];
        return { ...base, fillColor: bin.fill };
      }
      const role = roles.get(id)?.role;
      return role ? { ...base, fillColor: ROLE_FILL[role] } : { ...base, fillOpacity: 0 };
    },
    [mode, selectedId, edits, labelOf, roles],
  );

  const tooltipFor = useCallback(
    (f: RoofFeature) => {
      const p = f.properties;
      const mat = labelOf(f) ?? p.predicted_material ?? p.material ?? null;
      const parts = [`<strong>${p.building_id}</strong>`];
      if (mat) parts.push(MATERIAL_NAME[mat]);
      if (p.kwp != null) parts.push(`${num1.format(p.kwp)} kW`);
      return parts.join("<br>");
    },
    [labelOf],
  );

  const setLabel = useCallback(
    async (id: string, material: Material | null) => {
      if (!estateId || readonly) return;
      const prev = edits[id];
      setEdits((e) => ({ ...e, [id]: material }));
      try {
        await api.setLabel(estateId, id, material);
      } catch (err) {
        setEdits((e) => {
          const next = { ...e };
          if (prev === undefined) delete next[id];
          else next[id] = prev;
          return next;
        });
        setNotice(`Label not saved: ${(err as Error).message}`);
      }
    },
    [estateId, readonly, edits],
  );

  const nextUnlabelled = useCallback(() => {
    if (!roofs) return;
    const ids = roofs.features.map((f) => f.properties.building_id).sort();
    const start = selectedId ? ids.indexOf(selectedId) + 1 : 0;
    const order = [...ids.slice(start), ...ids.slice(0, start)];
    const next = order.find((id) => {
      const f = byId.get(id);
      return f && !labelOf(f);
    });
    setSelectedId(next ?? null);
    if (!next) setNotice("Every roof has a label.");
  }, [roofs, selectedId, byId, labelOf]);

  useEffect(() => {
    if (!labeling) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      const key = e.key.toLowerCase();
      if (key === "n") return nextUnlabelled();
      if (!selectedId) return;
      if (key in MATERIAL_KEY) {
        setLabel(selectedId, MATERIAL_KEY[key]);
        nextUnlabelled();
      } else if (key === "x" || key === "backspace") {
        setLabel(selectedId, null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [labeling, selectedId, setLabel, nextUnlabelled]);

  const retrain = async () => {
    if (!estateId) return;
    setBusy(true);
    setNotice(null);
    try {
      await api.train(estateId);
      setEdits({});
      await load(estateId);
      setNotice("Model retrained and every roof updated.");
    } catch (err) {
      setNotice((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const labelCount = useMemo(
    () => (roofs ? roofs.features.filter((f) => labelOf(f)).length : 0),
    [roofs, labelOf],
  );
  const changed = Object.keys(edits).length;
  const selected = selectedId ? byId.get(selectedId) ?? null : null;

  return (
    <div className="app">
      <svg width="0" height="0" aria-hidden="true" style={{ position: "absolute" }}>
        <defs>
          <pattern id="hazard" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="9" height="9" fill="#e3b23c" />
            <rect width="3.6" height="9" fill={INK} />
          </pattern>
        </defs>
      </svg>

      <main className="map-wrap">
        <MapView
          data={roofs}
          bbox={estate?.bbox ?? null}
          basemap={basemap}
          styleFor={styleFor}
          tooltipFor={tooltipFor}
          selectedId={selectedId}
          onSelect={setSelectedId}
        />
        {estate?.synthetic && (
          <p className="banner">
            Sample data: these roofs, readings and electricity bills are made up so you can try the
            app. This is not a real place.
          </p>
        )}
        <div className="map-tools" role="group" aria-label="Map colouring">
          {(["material", "capacity", "sharing"] as Mode[]).map((m) => (
            <button
              key={m}
              type="button"
              aria-pressed={mode === m}
              onClick={() => setMode(m)}
              disabled={m === "sharing" && !sharing}
            >
              {m === "material" ? "Roof material" : m === "capacity" ? "Solar capacity" : "Sharing"}
            </button>
          ))}
          {!estate?.synthetic && (
            <select
              aria-label="Background map"
              value={basemap}
              onChange={(e) => setBasemap(e.target.value as Basemap)}
            >
              <option value="streets">Street map</option>
              <option value="satellite">Satellite photo</option>
              <option value="none">No background</option>
            </select>
          )}
        </div>
      </main>

      <aside className="register">
        <header className="register__head">
          <h1 className="wordmark">RoofScan</h1>
          {estates.length > 1 ? (
            <select
              className="estate-select"
              aria-label="Estate"
              value={estateId ?? ""}
              onChange={(e) => setEstateId(e.target.value)}
            >
              {estates.map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name}
                </option>
              ))}
            </select>
          ) : (
            <p className="estate-name">{estate?.name}</p>
          )}
        </header>

        {notice && (
          <p className="notice" role="status">
            {notice}{" "}
            <button type="button" className="link" onClick={() => setNotice(null)}>
              Dismiss
            </button>
          </p>
        )}

        <section className="lede" aria-live="polite">
          <Lede summary={summary} roofs={roofs} />
        </section>

        {selected ? (
          <RoofDetails
            roof={selected}
            label={labelOf(selected)}
            role={roles.get(selected.properties.building_id) ?? null}
            readonly={readonly}
            onLabel={(m) => setLabel(selected.properties.building_id, m)}
            onClose={() => setSelectedId(null)}
          />
        ) : (
          <Legend mode={mode} summary={summary} sharing={sharing} />
        )}

        {!readonly && (
          <section className="block">
            <h2>Label roofs</h2>
            <label className="switch">
              <input type="checkbox" checked={labeling} onChange={(e) => setLabeling(e.target.checked)} />
              Keyboard labelling
            </label>
            {labeling && (
              <p className="hint">
                Click a roof, then press <kbd>M</kbd> metal, <kbd>R</kbd> RCC, <kbd>A</kbd> asbestos,{" "}
                <kbd>O</kbd> other, <kbd>X</kbd> to clear. <kbd>N</kbd> jumps to the next unlabelled
                roof.
              </p>
            )}
            <p className="meter">
              {num.format(labelCount)} of {num.format(roofs?.features.length ?? 0)} roofs labelled
              {changed > 0 && `, ${changed} changed since the last training`}
            </p>
            <button type="button" className="primary" onClick={retrain} disabled={busy}>
              {busy ? "Training…" : "Retrain with my labels"}
            </button>
          </section>
        )}

        <ModelNote summary={summary} />
      </aside>
    </div>
  );
}

function Lede({ summary, roofs }: { summary: Summary | null; roofs: RoofCollection | null }) {
  if (!roofs) return <p>Loading roofs…</p>;
  if (!summary)
    return (
      <p>
        {num.format(roofs.features.length)} roofs loaded. Label at least 20 of them and train the
        model to estimate their solar capacity.
      </p>
    );
  const s = summary;
  return (
    <>
      <p className="lede__main">
        These {num.format(s.buildings)} roofs could carry {power(s.total_kwp)} of solar
        {s.annual_mwh != null && <>, about {num.format(s.annual_mwh)}{"\u00a0"}MWh a year</>}.
      </p>
      {s.asbestos_roofs > 0 && (
        <p>
          {num.format(s.asbestos_roofs)} asbestos roofs are left out. Replacing them would add{" "}
          {power(s.extra_kwp_if_asbestos_reroofed)}.
        </p>
      )}
      {s.sharing?.solar_share_of_demand != null && (
        <p>
          Shared across the estate, rooftop solar would cover{" "}
          {Math.round(s.sharing.solar_share_of_demand * 100)}% of the electricity these units use
          in a year. {num.format(s.sharing.suppliers)} units would supply{" "}
          {num.format(s.sharing.receivers)} others.
        </p>
      )}
    </>
  );
}

function Legend({ mode, summary, sharing }: { mode: Mode; summary: Summary | null; sharing: SharingPlan | null }) {
  if (mode === "material") {
    return (
      <section className="block">
        <h2>Roof materials</h2>
        <table className="ledger">
          <tbody>
            {MATERIALS.map((m) => (
              <tr key={m}>
                <td>
                  <svg className="swatch" viewBox="0 0 18 18" aria-hidden="true">
                    <rect width="18" height="18" fill={MATERIAL_FILL[m]} stroke={INK} strokeWidth="1" />
                  </svg>
                </td>
                <th scope="row">
                  {MATERIAL_NAME[m]}
                  <span className="sub">{ASSUMPTION[m]}</span>
                </th>
                <td className="num">{num.format(summary?.by_material[m] ?? 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="hint">
          Thick outline: labelled by hand. Dashed outline: the model is unsure, worth checking.
        </p>
      </section>
    );
  }
  if (mode === "capacity") {
    return (
      <section className="block">
        <h2>Solar capacity per roof</h2>
        <table className="ledger">
          <tbody>
            {CAPACITY_BINS.map((b) => (
              <tr key={b.text}>
                <td>
                  <svg className="swatch" viewBox="0 0 18 18" aria-hidden="true">
                    <rect width="18" height="18" fill={b.fill} stroke={INK} strokeWidth="1" />
                  </svg>
                </td>
                <th scope="row">{b.text}</th>
                <td />
              </tr>
            ))}
          </tbody>
        </table>
        <p className="hint">
          Capacity counts usable area only: shade from taller neighbours in December is taken off.
        </p>
      </section>
    );
  }
  const counts = { supplier: 0, receiver: 0, self: 0 };
  sharing?.units.forEach((u) => (counts[u.role] += 1));
  return (
    <section className="block">
      <h2>Sharing across the estate</h2>
      <table className="ledger">
        <tbody>
          {(Object.keys(ROLE_FILL) as (keyof typeof ROLE_FILL)[]).map((r) => (
            <tr key={r}>
              <td>
                <svg className="swatch" viewBox="0 0 18 18" aria-hidden="true">
                  <rect width="18" height="18" fill={ROLE_FILL[r]} stroke={INK} strokeWidth="1" />
                </svg>
              </td>
              <th scope="row">{ROLE_TEXT[r]}</th>
              <td className="num">{num.format(counts[r])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="hint">
        Worked out on yearly totals. SolarShare reads this plan from <code>sharing_plan.json</code>.
      </p>
    </section>
  );
}

function RoofDetails({
  roof,
  label,
  role,
  readonly,
  onLabel,
  onClose,
}: {
  roof: RoofFeature;
  label: Material | null;
  role: SharingPlan["units"][number] | null;
  readonly: boolean;
  onLabel: (m: Material | null) => void;
  onClose: () => void;
}) {
  const p = roof.properties;
  const mat = label ?? p.predicted_material ?? p.material ?? null;
  const source = label
    ? "your label"
    : p.predicted_material
      ? `model, ${Math.round((p.confidence ?? 0) * 100)}% sure`
      : "not classified yet";
  const rows: [string, string][] = [
    ["Roof area", `${num.format(p.area_m2)} m²`],
  ];
  if (p.height_m != null) rows.push(["Height", `${num1.format(p.height_m)} m`]);
  if (p.shade_fraction != null) rows.push(["Shaded in December", `${Math.round(p.shade_fraction * 100)}%`]);
  if (p.usable_m2 != null) rows.push(["Usable for panels", `${num.format(p.usable_m2)} m²`]);
  if (p.kwp != null) rows.push(["Solar capacity", `${num1.format(p.kwp)} kW`]);
  if (p.annual_kwh != null) rows.push(["Yearly output", `${num.format(p.annual_kwh)} kWh`]);
  if (p.kwp_if_reroofed) rows.push(["If re-roofed", `${num1.format(p.kwp_if_reroofed)} kW`]);
  if (role) {
    rows.push(["Yearly use", `${num.format(role.consumption_kwh)} kWh`]);
    if (role.gives_kwh > 0) rows.push(["Could give", `${num.format(role.gives_kwh)} kWh`]);
    if (role.receives_kwh > 0) rows.push(["Could receive", `${num.format(role.receives_kwh)} kWh`]);
  }
  return (
    <section className="block roof">
      <div className="roof__head">
        <h2>Roof {p.building_id}</h2>
        <button type="button" className="link" onClick={onClose}>
          Close
        </button>
      </div>
      <p className="roof__material">
        {mat ? MATERIAL_NAME[mat] : "Material unknown"} <span className="sub">({source})</span>
      </p>
      {!readonly && (
        <div className="label-buttons" role="group" aria-label="Set roof material">
          {MATERIALS.map((m) => (
            <button key={m} type="button" aria-pressed={label === m} onClick={() => onLabel(m)}>
              {MATERIAL_NAME[m]}
            </button>
          ))}
          {label && (
            <button type="button" className="link" onClick={() => onLabel(null)}>
              Clear label
            </button>
          )}
        </div>
      )}
      <dl className="facts">
        {rows.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
      {p.flags && (
        <ul className="flags">
          {p.flags.split("; ").map((f) => (
            <li key={f}>{f.charAt(0).toUpperCase() + f.slice(1)}.</li>
          ))}
        </ul>
      )}
    </section>
  );
}

function ModelNote({ summary }: { summary: Summary | null }) {
  const m = summary?.model;
  return (
    <section className="block model-note">
      <h2>How the roofs were classified</h2>
      {m ? (
        <p>
          A {m.name.replace(/_/g, " ")} model reads each roof&rsquo;s Sentinel-2 colours, size and
          height. Tested on whole blocks of the estate it never saw, it scores{" "}
          {m.macro_f1.toFixed(2)} macro-F1, against {m.baseline_macro_f1.toFixed(2)} for always
          guessing the most common roof. Trained on {num.format(m.n_labels)} labelled roofs.
        </p>
      ) : (
        <p>No model yet. Label at least 20 roofs, with 3 or more of each material, then train.</p>
      )}
      {summary?.specific_yield_source && (
        <p className="sub">
          Yearly output uses {num.format(summary.specific_yield_kwh_per_kwp ?? 0)} kWh per kW of
          panels. Source: {summary.specific_yield_source}.
        </p>
      )}
    </section>
  );
}
