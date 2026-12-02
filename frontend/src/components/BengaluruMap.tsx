import { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import { Pause, Play } from 'lucide-react';
import type { CameraZone, FleetRoutes, Incident } from '../types';

interface BengaluruMapProps {
  cameras: CameraZone[];
  incidents: Incident[];
  fleetRoutes: FleetRoutes | null;
  selectedIncidentId: string | null;
  onSelectIncident: (eventId: string) => void;
}

const BENGALURU_CENTER: [number, number] = [12.9716, 77.5946];
const DEPOT_POS: [number, number] = [12.9767, 77.5713];

const TRUCK_COLORS: Record<string, string> = {
  'TRUCK-01': '#22d3ee', // cyan-400
  'TRUCK-02': '#34d399', // emerald-400
};

function interpolateAlongPolyline(polyline: [number, number][], progress: number): [number, number] {
  if (!polyline || polyline.length === 0) return DEPOT_POS;
  if (polyline.length === 1) return polyline[0];
  const clamped = ((progress % 1) + 1) % 1;
  const totalSegments = polyline.length - 1;
  const scaled = clamped * totalSegments;
  const idx = Math.min(totalSegments - 1, Math.floor(scaled));
  const frac = scaled - idx;
  const [lat1, lon1] = polyline[idx];
  const [lat2, lon2] = polyline[idx + 1];
  return [lat1 + (lat2 - lat1) * frac, lon1 + (lon2 - lon1) * frac];
}

export function BengaluruMap({
  cameras,
  incidents,
  fleetRoutes,
  selectedIncidentId,
  onSelectIncident,
}: BengaluruMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layersRef = useRef<L.LayerGroup | null>(null);
  const truckMarkersRef = useRef<Record<string, L.Marker>>({});
  const onSelectRef = useRef(onSelectIncident);
  onSelectRef.current = onSelectIncident;

  const [animating, setAnimating] = useState(true);
  const progressRef = useRef(0);

  // Initialize Leaflet map once
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = L.map(containerRef.current, {
      center: BENGALURU_CENTER,
      zoom: 12,
      zoomControl: true,
    });

    const cartoDark = L.tileLayer(
      'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
      {
        attribution: '&copy; OpenStreetMap &copy; CARTO',
        subdomains: 'abcd',
        maxZoom: 19,
      },
    );

    let fallbackAdded = false;
    cartoDark.on('tileerror', () => {
      if (fallbackAdded) return;
      fallbackAdded = true;
      L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; OpenStreetMap contributors',
        maxZoom: 19,
      }).addTo(map);
    });

    cartoDark.addTo(map);
    layersRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
      layersRef.current = null;
    };
  }, []);

  // Render depot, camera zones, incidents, polylines, stop badges
  useEffect(() => {
    const map = mapRef.current;
    const group = layersRef.current;
    if (!map || !group) return;

    group.clearLayers();
    truckMarkersRef.current = {};

    const cameraMap = new Map<string, CameraZone>();
    cameras.forEach((cam) => cameraMap.set(cam.camera_id, cam));

    // 1. Depot Marker
    const depotIcon = L.divIcon({
      className: '',
      iconSize: [28, 28],
      iconAnchor: [14, 14],
      html: `<div style="width:28px;height:28px;border-radius:8px;background:#0f172a;border:2px solid #f59e0b;display:flex;align-items:center;justify-content:center;color:#fbbf24;font-weight:800;font-size:12px;box-shadow:0 0 12px rgba(245,158,11,0.5);">D</div>`,
    });
    L.marker(DEPOT_POS, { icon: depotIcon })
      .bindPopup(
        `<div style="font-size:12px;"><strong>BBMP Central Yard, Majestic</strong><br/><span style="color:#94a3b8;">Fleet Depot (2 Compactors)</span></div>`,
      )
      .addTo(group);

    // 2. Camera Zone Markers (subtle slate when clean)
    cameras.forEach((cam) => {
      const hasActive = incidents.some(
        (inc) => inc.camera_id === cam.camera_id && inc.cleanup_status !== 'resolved',
      );
      const camIcon = L.divIcon({
        className: '',
        iconSize: [20, 20],
        iconAnchor: [10, 10],
        html: `<div style="width:20px;height:20px;border-radius:9999px;background:${
          hasActive ? 'rgba(30,41,59,0.9)' : 'rgba(51,65,85,0.85)'
        };border:1.5px solid ${
          hasActive ? '#64748b' : '#94a3b8'
        };display:flex;align-items:center;justify-content:center;color:#e2e8f0;font-size:9px;font-weight:700;">${cam.camera_id.replace('CAM_', '')}</div>`,
      });
      L.marker([cam.lat, cam.lon], { icon: camIcon, zIndexOffset: 100 })
        .bindPopup(
          `<div style="font-size:12px;min-width:170px;">
            <div style="font-weight:700;color:#f8fafc;">${cam.camera_id} · ${cam.name}</div>
            <div style="color:#94a3b8;margin-top:2px;">Zone: ${cam.zone_type}</div>
            <div style="margin-top:4px;">Env Risk: <strong>${cam.default_env_risk}</strong> · Obstruction: <strong>${cam.default_obstruction}</strong></div>
          </div>`,
        )
        .addTo(group);
    });

    // 3. Truck Polylines & Numbered Stop Badges
    if (fleetRoutes?.routes) {
      fleetRoutes.routes.forEach((route) => {
        const color = TRUCK_COLORS[route.truck_id] ?? '#38bdf8';
        if (route.polyline && route.polyline.length > 1) {
          L.polyline(route.polyline, {
            color,
            weight: 4,
            opacity: 0.85,
            dashArray: route.stops.length > 0 ? undefined : '6 6',
          }).addTo(group);
        }

        // Numbered stop badges
        route.stops.forEach((stop, index) => {
          const cam = cameraMap.get(stop.camera_id);
          if (!cam) return;
          const badgeIcon = L.divIcon({
            className: '',
            iconSize: [22, 22],
            iconAnchor: [-6, 22],
            html: `<div style="width:20px;height:20px;border-radius:9999px;background:${color};color:#020617;font-weight:800;font-size:11px;display:flex;align-items:center;justify-content:center;border:2px solid #0f172a;box-shadow:0 2px 6px rgba(0,0,0,0.6);">${
              index + 1
            }</div>`,
          });
          L.marker([cam.lat, cam.lon], { icon: badgeIcon, zIndexOffset: 500 })
            .on('click', () => onSelectRef.current(stop.incident_id))
            .addTo(group);
        });

        // Animated truck marker
        const startPos = interpolateAlongPolyline(route.polyline, progressRef.current);
        const truckIcon = L.divIcon({
          className: '',
          iconSize: [30, 30],
          iconAnchor: [15, 15],
          html: `<div style="width:30px;height:30px;border-radius:9999px;background:#0f172a;border:2.5px solid ${color};color:${color};font-weight:800;font-size:10px;display:flex;align-items:center;justify-content:center;box-shadow:0 0 12px ${color}80;">T${route.truck_id.slice(-1)}</div>`,
        });
        const marker = L.marker(startPos, { icon: truckIcon, zIndexOffset: 900 })
          .bindPopup(
            `<div style="font-size:12px;"><strong>${route.truck_id}</strong> (${route.truck_name})<br/>Stops: ${route.stops.length} · Load: ${route.load_kg} kg (${route.utilization_pct}%)</div>`,
          )
          .addTo(group);
        truckMarkersRef.current[route.truck_id] = marker;
      });
    }

    // 4. Incident Markers (color-coded by severity_tier / resolved)
    incidents.forEach((inc) => {
      const cam = cameraMap.get(inc.camera_id);
      if (!cam) return;
      const isResolved = inc.cleanup_status === 'resolved';
      const isSelected = inc.event_id === selectedIncidentId;

      let bg = '#3b82f6'; // low = blue
      let ring = 'rgba(59,130,246,0.45)';
      if (isResolved) {
        bg = '#10b981'; // resolved = muted green
        ring = 'rgba(16,185,129,0.25)';
      } else if (inc.severity_tier === 'critical') {
        bg = '#ef4444'; // critical = pulsing red
        ring = 'rgba(239,68,68,0.6)';
      } else if (inc.severity_tier === 'medium') {
        bg = '#f59e0b'; // medium = amber
        ring = 'rgba(245,158,11,0.5)';
      }

      const pulseHtml =
        !isResolved && inc.severity_tier === 'critical'
          ? `<div class="marker-pulse-critical" style="position:absolute;inset:-6px;border-radius:9999px;border:2px solid #ef4444;"></div>`
          : '';

      const selectedRing = isSelected
        ? 'box-shadow:0 0 0 3px #ffffff, 0 0 16px ' + ring + ';'
        : 'box-shadow:0 0 10px ' + ring + ';';

      const incIcon = L.divIcon({
        className: '',
        iconSize: [24, 24],
        iconAnchor: [12, 12],
        html: `<div style="position:relative;width:24px;height:24px;display:flex;align-items:center;justify-content:center;">
          ${pulseHtml}
          <div style="width:18px;height:18px;border-radius:9999px;background:${bg};border:2px solid #0f172a;${selectedRing}opacity:${
            isResolved ? 0.65 : 1
          };"></div>
        </div>`,
      });

      L.marker([cam.lat, cam.lon], {
        icon: incIcon,
        zIndexOffset: isSelected ? 1000 : 700,
      })
        .on('click', () => onSelectRef.current(inc.event_id))
        .addTo(group);
    });
  }, [cameras, incidents, fleetRoutes, selectedIncidentId]);

  // Smooth truck animation loop
  useEffect(() => {
    if (!animating || !fleetRoutes?.routes?.length) return;
    const interval = window.setInterval(() => {
      progressRef.current = (progressRef.current + 0.008) % 1;
      fleetRoutes.routes.forEach((route) => {
        const marker = truckMarkersRef.current[route.truck_id];
        if (marker && route.polyline && route.polyline.length > 1 && route.stops.length > 0) {
          const nextPos = interpolateAlongPolyline(route.polyline, progressRef.current);
          marker.setLatLng(nextPos);
        }
      });
    }, 80);

    return () => window.clearInterval(interval);
  }, [animating, fleetRoutes]);

  return (
    <div className="relative h-full min-h-[420px] w-full overflow-hidden rounded-2xl border border-slate-800 bg-slate-900">
      <div ref={containerRef} className="h-full w-full" />

      {/* Top-right Map Controls & Legend */}
      <div className="pointer-events-auto absolute right-3 top-3 z-[400] flex flex-col items-end gap-2">
        <button
          type="button"
          onClick={() => setAnimating((prev) => !prev)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900/95 px-3 py-1.5 text-xs font-semibold text-slate-200 ring-1 ring-slate-700 backdrop-blur transition hover:bg-slate-800"
        >
          {animating ? <Pause className="h-3.5 w-3.5 text-cyan-300" /> : <Play className="h-3.5 w-3.5 text-emerald-300" />}
          {animating ? 'Pause Fleet' : 'Play Fleet'}
        </button>

        <div className="rounded-xl bg-slate-950/90 px-3 py-2 text-[11px] text-slate-300 ring-1 ring-slate-800 backdrop-blur">
          <div className="flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-full bg-rose-500" /> Critical
            <span className="ml-1.5 h-2.5 w-2.5 rounded-full bg-amber-500" /> Medium
            <span className="ml-1.5 h-2.5 w-2.5 rounded-full bg-blue-500" /> Low
            <span className="ml-1.5 h-2.5 w-2.5 rounded-full bg-emerald-500" /> Resolved
          </div>
          <div className="mt-1 flex items-center gap-3 text-slate-400">
            <span className="inline-flex items-center gap-1">
              <span className="inline-block h-0.5 w-3 bg-cyan-400" /> TRUCK-01
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="inline-block h-0.5 w-3 bg-emerald-400" /> TRUCK-02
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
