import { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import type { CameraZone, FleetRoutes, Incident } from '../types';
import { caseStage, severityLabel } from '../utils/caseStage';

interface BengaluruMapProps {
  cameras: CameraZone[];
  incidents: Incident[];
  fleetRoutes: FleetRoutes | null;
  selectedIncidentId: string | null;
  onSelectIncident: (eventId: string) => void;
  /** Critical cases not yet acknowledged: the only markers that pulse. */
  pulsingIds: Set<string>;
}

const BENGALURU_CENTER: [number, number] = [12.9716, 77.5946];
const DEPOT_POS: [number, number] = [12.9767, 77.5713];
const TILE_TIMEOUT_MS = 4000;

// Read the tokens once so the map draws in the same palette as the CSS.
function token(name: string, fallback: string): string {
  if (typeof window === 'undefined') return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

const C = {
  ink: () => token('--color-ink', '#17233b'),
  muted: () => token('--color-ink-muted', '#5a6680'),
  rule: () => token('--color-rule', '#d5dbe3'),
  steel: () => token('--color-steel', '#6b7a90'),
  critical: () => token('--color-critical', '#c4302b'),
  medium: () => token('--color-medium', '#d08a1a'),
  low: () => token('--color-low', '#8792a6'),
  cleared: () => token('--color-cleared', '#1e6b4f'),
  surface: () => token('--color-surface', '#ffffff'),
};

/** Truck 01: solid ink. Truck 02 (and any others): dashed steel. Never by hue. */
export function truckStyle(truckId: string, index: number) {
  const first = truckId === 'TRUCK-01' || (truckId !== 'TRUCK-02' && index === 0);
  return first
    ? { color: C.ink(), dashArray: undefined as string | undefined, label: truckLabel(truckId), kind: 'solid' as const }
    : { color: C.steel(), dashArray: '8 6', label: truckLabel(truckId), kind: 'dashed' as const };
}

export function truckLabel(truckId: string): string {
  const n = truckId.match(/(\d+)$/)?.[1];
  return n ? `Truck ${n}` : truckId;
}

const esc = (s: string) =>
  s.replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]!);

export function BengaluruMap({
  cameras,
  incidents,
  fleetRoutes,
  selectedIncidentId,
  onSelectIncident,
  pulsingIds,
}: BengaluruMapProps) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layersRef = useRef<L.LayerGroup | null>(null);
  const offlineLayerRef = useRef<L.LayerGroup | null>(null);
  const fittedRef = useRef(false);
  const userMovedRef = useRef(false);
  const boundsRef = useRef<L.LatLngBounds | null>(null);
  const onSelectRef = useRef(onSelectIncident);
  onSelectRef.current = onSelectIncident;

  const [offline, setOffline] = useState(false);
  const [tilesConfigured, setTilesConfigured] = useState(true);

  // Init once: light tiles with an offline fallback that keeps every vector layer.
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current, {
      center: BENGALURU_CENTER,
      zoom: 12,
      zoomControl: true,
      attributionControl: true,
    });
    map.zoomControl.setPosition('topleft');

    // Street tiles are opt-in (VITE_TILE_URL, e.g. a local tile server or a keyed provider).
    // Without one, the paper map is the map: the demo runs offline and public CARTO tiles now need a key.
    const tileUrl = (import.meta.env.VITE_TILE_URL as string | undefined) ?? '';
    const tiles = L.tileLayer(tileUrl || 'about:blank', {
      attribution: (import.meta.env.VITE_TILE_ATTRIBUTION as string | undefined) ?? '&copy; OpenStreetMap contributors',
      maxZoom: 19,
    });

    let gotTile = false;
    let errors = 0;
    let wentOffline = false;
    const goOffline = () => {
      if (wentOffline) return;
      wentOffline = true;
      map.removeLayer(tiles);
      map.attributionControl.setPrefix(false);
      setOffline(true);
    };
    tiles.on('tileload', () => {
      gotTile = true;
    });
    tiles.on('tileerror', () => {
      errors += 1;
      if (!gotTile && errors >= 2) goOffline();
    });

    if (!tileUrl) {
      wentOffline = true;
      map.attributionControl.setPrefix(false);
      setOffline(true);
      setTilesConfigured(false);
    } else if (typeof navigator !== 'undefined' && navigator.onLine === false) {
      goOffline();
    } else {
      tiles.addTo(map);
    }
    const timer = window.setTimeout(() => {
      if (!gotTile) goOffline();
    }, TILE_TIMEOUT_MS);

    offlineLayerRef.current = L.layerGroup().addTo(map);
    layersRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    // Panes resize when the inspector opens; keep Leaflet in sync.
    // Until the operator pans or zooms, keep the whole network framed as panes resize.
    const container = map.getContainer();
    const markTouched = () => {
      userMovedRef.current = true;
    };
    container.addEventListener('pointerdown', markTouched);
    container.addEventListener('wheel', markTouched, { passive: true });
    const ro = new ResizeObserver(() => {
      map.invalidateSize({ animate: false });
      if (!userMovedRef.current && boundsRef.current) map.fitBounds(boundsRef.current, { padding: [36, 36], animate: false });
    });
    if (wrapRef.current) ro.observe(wrapRef.current);

    return () => {
      window.clearTimeout(timer);
      ro.disconnect();
      map.remove();
      mapRef.current = null;
      layersRef.current = null;
      offlineLayerRef.current = null;
    };
  }, []);

  // Offline ground: a paper graticule so the city still has a frame of reference.
  useEffect(() => {
    const map = mapRef.current;
    const group = offlineLayerRef.current;
    if (!map || !group) return;
    group.clearLayers();
    map.getContainer().classList.toggle('map-offline', offline);
    if (!offline) return;
    const rule = C.rule();
    // 0.02Â° lines (about 2 km), heavier every 0.1Â°. Integer steps avoid float drift.
    for (let i = 0; i <= 18; i += 1) {
      const lat = 12.8 + i * 0.02;
      L.polyline([[lat, 77.4], [lat, 77.86]], { color: rule, weight: i % 5 === 0 ? 1.25 : 0.6, interactive: false }).addTo(group);
    }
    for (let i = 0; i <= 23; i += 1) {
      const lon = 77.4 + i * 0.02;
      L.polyline([[12.8, lon], [13.16, lon]], { color: rule, weight: i % 5 === 0 ? 1.25 : 0.6, interactive: false }).addTo(group);
    }
  }, [offline]);

  // Data layers: zones, routes, depot, stops, cases.
  useEffect(() => {
    const map = mapRef.current;
    const group = layersRef.current;
    if (!map || !group) return;
    group.clearLayers();

    const camById = new Map(cameras.map((c) => [c.camera_id, c]));
    const ink = C.ink();

    // Zones
    cameras.forEach((cam) => {
      L.circle([cam.lat, cam.lon], {
        radius: 600,
        color: C.muted(),
        weight: 1,
        opacity: 0.5,
        fillColor: C.surface(),
        fillOpacity: offline ? 0.7 : 0.25,
        interactive: false,
      })
        .bindTooltip(esc(cam.name), {
          permanent: true,
          direction: 'bottom',
          offset: [0, 14],
          className: 'zone-label',
        })
        .addTo(group);
    });

    // A camera can have several cases; spread them in a row so none hides under another.
    const atCamera = new Map<string, string[]>();
    [...incidents]
      .sort((a, b) => Date.parse(a.detected_at) - Date.parse(b.detected_at))
      .forEach((inc) => atCamera.set(inc.camera_id, [...(atCamera.get(inc.camera_id) ?? []), inc.event_id]));
    const fanOffset = (cameraId: string, eventId: string) => {
      const ids = atCamera.get(cameraId) ?? [];
      return (ids.indexOf(eventId) - (ids.length - 1) / 2) * 22;
    };
    // Routes
    fleetRoutes?.routes.forEach((route, idx) => {
      const style = truckStyle(route.truck_id, idx);
      if (route.polyline?.length > 1) {
        L.polyline(route.polyline, {
          color: style.color,
          weight: 3,
          opacity: 0.95,
          dashArray: style.dashArray,
          interactive: false,
        }).addTo(group);
        // Label the line itself on its longest leg, away from the crowded depot.
        let a = route.polyline[0];
        let b = route.polyline[1];
        for (let k = 1; k < route.polyline.length - 1; k += 1) {
          const p = route.polyline[k];
          const q = route.polyline[k + 1];
          if (Math.hypot(q[0] - p[0], q[1] - p[1]) > Math.hypot(b[0] - a[0], b[1] - a[1])) {
            a = p;
            b = q;
          }
        }
        const mid: [number, number] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        L.tooltip({ permanent: true, direction: 'center', className: 'route-label' })
          .setLatLng(mid)
          .setContent(`${style.label}, ${route.stops.length} ${route.stops.length === 1 ? 'stop' : 'stops'}`)
          .addTo(group);
      }
      route.stops.forEach((stop, i) => {
        const cam = camById.get(stop.camera_id);
        if (!cam) return;
        const dashed = style.kind === 'dashed';
        L.marker([cam.lat, cam.lon], {
          icon: L.divIcon({
            className: '',
            iconSize: [20, 20],
            iconAnchor: [-8 - fanOffset(stop.camera_id, stop.incident_id), 24],
            html: `<div style="width:20px;height:20px;display:flex;align-items:center;justify-content:center;background:#fff;color:${ink};border:1.5px ${dashed ? 'dashed' : 'solid'} ${style.color};border-radius:3px;font:700 12px/1 var(--font-sans);">${i + 1}</div>`,
          }),
          zIndexOffset: 500,
          title: `${style.label}, stop ${i + 1}: ${cam.name}`,
          keyboard: false,
        })
          .on('click', () => onSelectRef.current(stop.incident_id))
          .addTo(group);
      });
    });

    // Depot
    L.marker(DEPOT_POS, {
      icon: L.divIcon({
        className: '',
        iconSize: [56, 22],
        iconAnchor: [28, 11],
        html: `<div style="height:22px;display:flex;align-items:center;justify-content:center;background:${ink};color:#fff;border-radius:3px;font:600 12px/1 var(--font-sans);">Depot</div>`,
      }),
      zIndexOffset: 400,
      title: 'BBMP Central Yard, Majestic (truck depot)',
      keyboard: false,
    })
      .bindPopup('<strong>BBMP Central Yard, Majestic</strong><br/>Truck depot')
      .addTo(group);

    // Cases: draw the most important last so it sits on top.
    const ordered = [...incidents].sort((a, b) => a.severity_score - b.severity_score);
    ordered.forEach((inc) => {
      const cam = camById.get(inc.camera_id);
      if (!cam) return;
      const stage = caseStage(inc);
      const cleared = stage.stage === 'cleared';
      const selected = inc.event_id === selectedIncidentId;
      const cancelled = Boolean(stage.cancelled);
      const pulse = pulsingIds.has(inc.event_id) && !cleared && !cancelled;
      const fill = cleared || cancelled
        ? C.surface()
        : inc.severity_tier === 'critical'
          ? C.critical()
          : inc.severity_tier === 'medium'
            ? C.medium()
            : C.low();
      const border = cleared ? C.cleared() : cancelled ? C.muted() : '#fff';
      const outer = selected ? `box-shadow:0 0 0 2px #fff,0 0 0 4.5px ${ink};` : `box-shadow:0 0 0 1px ${ink}33;`;
      const html = `<div style="position:relative;width:18px;height:18px;">
          ${pulse ? '<span class="marker-pulse"></span>' : ''}
          <span style="position:absolute;inset:0;border-radius:9999px;background:${fill};border:2px solid ${border};${outer}"></span>
        </div>`;
      const label = `${cam.name}: ${cleared ? 'cleared' : `${severityLabel(inc.severity_tier).toLowerCase()} ${Math.round(inc.severity_score)}`}, ${stage.label.toLowerCase()}`;
      L.marker([cam.lat, cam.lon], {
        icon: L.divIcon({ className: '', iconSize: [18, 18], iconAnchor: [9 - fanOffset(inc.camera_id, inc.event_id), 9], html }),
        zIndexOffset: selected ? 1000 : cleared ? 600 : 700,
        title: label,
        alt: label,
        keyboard: true,
      })
        .on('click', () => onSelectRef.current(inc.event_id))
        .on('keypress', (e: L.LeafletKeyboardEvent) => {
          if (e.originalEvent.key === 'Enter') onSelectRef.current(inc.event_id);
        })
        .addTo(group);
    });

    if (!fittedRef.current && cameras.length) {
      fittedRef.current = true;
      const pts = cameras.map((c) => [c.lat, c.lon] as [number, number]).concat([DEPOT_POS]);
      boundsRef.current = L.latLngBounds(pts);
      map.invalidateSize({ animate: false });
      map.fitBounds(boundsRef.current, { padding: [36, 36], animate: false });
    }
  }, [cameras, incidents, fleetRoutes, selectedIncidentId, pulsingIds, offline]);

  // Centre on the selected case without changing zoom.
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !selectedIncidentId) return;
    const inc = incidents.find((i) => i.event_id === selectedIncidentId);
    const cam = inc && cameras.find((c) => c.camera_id === inc.camera_id);
    if (!cam) return;
    // Only pan when the case is actually off-screen; panning for nothing pushes the network out of view.
    if (!map.getBounds().pad(-0.03).contains([cam.lat, cam.lon])) {
      map.panTo([cam.lat, cam.lon], { animate: !window.matchMedia('(prefers-reduced-motion: reduce)').matches });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedIncidentId]);

  const routes = fleetRoutes?.routes ?? [];

  return (
    <div ref={wrapRef} className="relative h-full min-h-[280px] w-full overflow-hidden bg-paper">
      <div ref={containerRef} className="h-full w-full" />

      {offline && tilesConfigured && (
        <p className="absolute left-3 top-3 z-[400] max-w-[300px] rounded-case border border-rule bg-surface px-3 py-2 text-meta text-ink">
          <span className="font-semibold">Street map unavailable offline.</span>{' '}
          <span className="text-ink-muted">Zones, routes and cases are still current.</span>
        </p>
      )}

      {/* Legend */}
      <div className="absolute bottom-3 left-3 z-[400] rounded-case border border-rule bg-surface px-3 py-2 text-meta">
        <ul className="flex flex-wrap items-center gap-x-3 gap-y-1">
          {(['critical', 'medium', 'low'] as const).map((t) => (
            <li key={t} className="flex items-center gap-1.5">
              <span
                aria-hidden="true"
                className={`h-2.5 w-2.5 rounded-full ${t === 'critical' ? 'bg-critical' : t === 'medium' ? 'bg-medium' : 'bg-low'}`}
              />
              {severityLabel(t)}
            </li>
          ))}
          <li className="flex items-center gap-1.5">
            <span aria-hidden="true" className="h-2.5 w-2.5 rounded-full border-2 border-cleared bg-surface" />
            Cleared
          </li>
        </ul>
        {routes.length > 0 && (
          <ul className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-rule pt-1.5">
            {routes.map((r, i) => {
              const s = truckStyle(r.truck_id, i);
              return (
                <li key={r.truck_id} className="flex items-center gap-1.5">
                  <svg width="26" height="6" aria-hidden="true">
                    <line
                      x1="0"
                      y1="3"
                      x2="26"
                      y2="3"
                      stroke={s.color}
                      strokeWidth="3"
                      strokeDasharray={s.dashArray}
                    />
                  </svg>
                  {s.label}
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
}
