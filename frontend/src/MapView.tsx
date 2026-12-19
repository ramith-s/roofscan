import { useEffect, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type { RoofCollection, RoofFeature } from "./api";

export type Basemap = "none" | "streets" | "satellite";

interface Props {
  data: RoofCollection | null;
  bbox: [number, number, number, number] | null;
  basemap: Basemap;
  styleFor: (f: RoofFeature) => L.PathOptions;
  tooltipFor: (f: RoofFeature) => string;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
}

const TILES: Record<Exclude<Basemap, "none">, { url: string; attribution: string; maxZoom: number }> = {
  streets: {
    url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 19,
  },
  satellite: {
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attribution: "Imagery &copy; Esri, Maxar, Earthstar Geographics (view only)",
    maxZoom: 19,
  },
};

export default function MapView({ data, bbox, basemap, styleFor, tooltipFor, selectedId, onSelect }: Props) {
  const el = useRef<HTMLDivElement>(null);
  const map = useRef<L.Map | null>(null);
  const roofs = useRef<L.GeoJSON | null>(null);
  const tiles = useRef<L.TileLayer | null>(null);
  const latest = useRef({ styleFor, tooltipFor, onSelect, selectedId });
  latest.current = { styleFor, tooltipFor, onSelect, selectedId };

  useEffect(() => {
    if (!el.current || map.current) return;
    const m = L.map(el.current, {
      zoomControl: true,
      attributionControl: true,
      minZoom: 13,
      maxZoom: 20,
      zoomSnap: 0.25,
    });
    m.setView([10.92, 76.96], 16);
    m.on("click", () => latest.current.onSelect(null));
    map.current = m;
    return () => {
      m.remove();
      map.current = null;
    };
  }, []);

  useEffect(() => {
    const m = map.current;
    if (!m) return;
    tiles.current?.remove();
    tiles.current = null;
    if (basemap !== "none") {
      const t = TILES[basemap];
      tiles.current = L.tileLayer(t.url, { attribution: t.attribution, maxZoom: 20, maxNativeZoom: t.maxZoom });
      tiles.current.addTo(m);
    }
    el.current?.classList.toggle("map--blank", basemap === "none");
  }, [basemap]);

  useEffect(() => {
    const m = map.current;
    if (!m) return;
    roofs.current?.remove();
    roofs.current = null;
    if (!data) return;
    const layer = L.geoJSON(data as unknown as GeoJSON.FeatureCollection, {
      style: (f) => latest.current.styleFor(f as unknown as RoofFeature),
      onEachFeature: (f, lyr) => {
        const roof = f as unknown as RoofFeature;
        lyr.bindTooltip(() => latest.current.tooltipFor(roof), { sticky: true, className: "roof-tip" });
        lyr.on("click", (e) => {
          L.DomEvent.stopPropagation(e);
          latest.current.onSelect(roof.properties.building_id);
        });
      },
    });
    layer.addTo(m);
    roofs.current = layer;
  }, [data]);

  // Zoom to the estate only when the estate changes, not after every retrain.
  const bboxKey = bbox ? bbox.join(",") : "";
  useEffect(() => {
    const m = map.current;
    if (!m || !bbox) return;
    m.fitBounds(
      [
        [bbox[1], bbox[0]],
        [bbox[3], bbox[2]],
      ],
      { padding: [16, 16] },
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bboxKey]);

  // Restyle without rebuilding when the colouring mode, labels or selection change.
  useEffect(() => {
    const layer = roofs.current;
    if (!layer) return;
    layer.setStyle((f) => styleFor(f as unknown as RoofFeature));
    layer.eachLayer((lyr) => {
      const f = (lyr as L.Polygon).feature as unknown as RoofFeature | undefined;
      if (f && f.properties.building_id === selectedId) {
        const poly = lyr as L.Polygon;
        poly.bringToFront();
        const m = map.current;
        if (m && !m.getBounds().contains(poly.getBounds())) m.panTo(poly.getBounds().getCenter());
      }
    });
  }, [styleFor, selectedId]);

  return <div ref={el} className="map" role="application" aria-label="Map of estate roofs" />;
}
