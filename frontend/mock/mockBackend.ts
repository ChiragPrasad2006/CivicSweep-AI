/**
 * DEV-ONLY mock of the CivicSweep backend, for viewing the UI on machines where the
 * Python API can't run. Registered by vite.config.ts only in `--mode mock`
 * (npm run dev:mock) and only for the dev server (`apply: 'serve'`), so none of
 * this reaches a production build.
 *
 * Seeds:
 *  - cameras mirrored from backend/routing/seed_bengaluru.py
 *  - real incident reports from outputs/stage2_incidents/<id>/incident_report.json
 *  - a handful of synthetic cases (no media) to cover every lifecycle stage
 *  - outputs/phase4_routing_benchmark.json
 * State is in memory and resets when the dev server restarts.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { IncomingMessage, ServerResponse } from 'node:http';
import type { Plugin } from 'vite';
import { WebSocketServer, type WebSocket } from 'ws';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const STAGE2 = path.join(REPO, 'outputs', 'stage2_incidents');
const BENCHMARK = path.join(REPO, 'outputs', 'phase4_routing_benchmark.json');

const ROAD_FACTOR = 1.35;
const SPEED_KMH = 25;
const FUEL_KM_PER_L = 3.5;
const CAPACITY_KG = 2500;
const DEPOT = { lat: 12.9767, lon: 77.5713 };

// Mirror of backend/routing/seed_bengaluru.py CAMERAS
const CAMERAS = [
  ['CAM_01', 'KR Market / Market Road', 12.9634, 77.5761, 'market', 95, 70],
  ['CAM_02', 'Whitefield Main Road', 12.9698, 77.7499, 'commercial', 55, 55],
  ['CAM_03', 'Indiranagar 100ft Road', 12.9719, 77.6412, 'commercial', 60, 60],
  ['CAM_04', 'Koramangala 80ft Road', 12.9352, 77.6245, 'residential', 45, 45],
  ['CAM_05', 'Shivajinagar Bus Stand', 12.9856, 77.6068, 'transit_hub', 85, 75],
  ['CAM_06', 'Jayanagar 4th Block', 12.925, 77.5938, 'residential', 45, 40],
  ['CAM_07', 'Hebbal Junction (lake drain)', 13.0358, 77.597, 'lake_drain', 90, 65],
  ['CAM_08', 'Silk Board Junction', 12.9166, 77.6229, 'high_traffic_junction', 80, 90],
].map(([camera_id, name, lat, lon, zone_type, env, obs]) => ({
  camera_id: camera_id as string,
  name: name as string,
  lat: lat as number,
  lon: lon as number,
  zone_type: zone_type as string,
  default_env_risk: env as number,
  default_obstruction: obs as number,
  roi_polygon: [
    [0.1, 0.45],
    [0.9, 0.45],
    [0.9, 0.95],
    [0.1, 0.95],
  ],
}));
const camById = new Map(CAMERAS.map((c) => [c.camera_id, c]));

type Rec = Record<string, unknown> & {
  event_id: string;
  camera_id: string;
  severity_score: number;
  severity_tier: 'critical' | 'medium' | 'low';
  estimated_waste_kg: number;
  verification_status: string;
  cleanup_status: string;
};

const minutesAgo = (m: number) => new Date(Date.now() - m * 60_000).toISOString();

function tierFor(score: number): Rec['severity_tier'] {
  return score >= 70 ? 'critical' : score >= 40 ? 'medium' : 'low';
}

function baseIncident(over: Partial<Rec> & Pick<Rec, 'event_id' | 'camera_id' | 'severity_score'>): Rec {
  const cam = camById.get(over.camera_id)!;
  const detected = (over.detected_at as string) ?? minutesAgo(5);
  return {
    trigger_path: 'active_toss',
    offender_vehicle_id: 'veh_1',
    vehicle_class: 'motorcycle',
    waste_class: 'garbage_bag',
    stage1_confidence: 0.88,
    plate_text: null,
    plate_status: 'unreadable',
    ocr_confidence: 0,
    accumulation_pct: 50,
    duration_hours: 2,
    env_risk: cam.default_env_risk,
    obstruction: cam.default_obstruction,
    severity_tier: tierFor(over.severity_score),
    estimated_waste_kg: 200,
    verification_status: 'awaiting_verification',
    cleanup_status: 'queued',
    corrected_plate: null,
    verify_notes: null,
    post_cleanup_coverage_pct: null,
    verified_by: null,
    masked_keyframes: {},
    selected_crops: [],
    clip_buffer_mp4: null,
    best_plate_crop: null,
    detected_at: detected,
    created_at: detected,
    ...over,
  } as Rec;
}

function mediaUrlsFor(inc: Rec) {
  const dir = path.join(STAGE2, inc.event_id);
  if (!fs.existsSync(dir)) {
    return { masked_keyframes: {}, clip: null, best_plate_crop: null, plate_crops_dir: null };
  }
  const kf: Record<string, string> = {};
  for (const name of ['pre_throw', 'mid_throw', 'post_throw']) {
    if (fs.existsSync(path.join(dir, 'masked_keyframes', `${name}.jpg`))) {
      kf[name] = `/media/incidents/${inc.event_id}/masked_keyframes/${name}.jpg`;
    }
  }
  const clip = fs.existsSync(path.join(dir, 'clip_buffer.mp4'))
    ? `/media/incidents/${inc.event_id}/clip_buffer.mp4`
    : null;
  const plate = fs.existsSync(path.join(dir, 'best_plate_crop.jpg'))
    ? `/media/incidents/${inc.event_id}/best_plate_crop.jpg`
    : null;
  return { masked_keyframes: kf, clip, best_plate_crop: plate, plate_crops_dir: null };
}

const withMedia = (inc: Rec) => ({ ...inc, media_urls: mediaUrlsFor(inc) });

function loadRealIncidents(): Rec[] {
  if (!fs.existsSync(STAGE2)) return [];
  const out: Rec[] = [];
  for (const id of fs.readdirSync(STAGE2)) {
    const file = path.join(STAGE2, id, 'incident_report.json');
    if (!fs.existsSync(file)) continue;
    const r = JSON.parse(fs.readFileSync(file, 'utf-8'));
    out.push(
      baseIncident({
        event_id: r.event_id,
        camera_id: r.camera_id,
        trigger_path: r.trigger_path,
        offender_vehicle_id: r.offender_vehicle_id,
        vehicle_class: r.vehicle_class,
        waste_class: r.waste_class,
        stage1_confidence: r.stage1_confidence,
        plate_text: r.plate_text,
        plate_status: r.plate_status,
        ocr_confidence: r.ocr_confidence,
        selected_crops: r.selected_crops ?? [],
        masked_keyframes: r.masked_keyframes ?? {},
        clip_buffer_mp4: r.clip_buffer_mp4,
        verification_status: r.verification_status ?? 'awaiting_verification',
        accumulation_pct: 65,
        duration_hours: 1.5,
        severity_score: 82.5,
        estimated_waste_kg: 450,
        detected_at: minutesAgo(3),
      }),
    );
  }
  return out;
}

function seed(): Rec[] {
  return [
    ...loadRealIncidents(),
    baseIncident({
      event_id: 'evt_mock_hebbal_01', camera_id: 'CAM_07', severity_score: 77.2,
      vehicle_class: 'truck', plate_text: 'KA04MN2231', plate_status: 'read', ocr_confidence: 0.91,
      accumulation_pct: 70, duration_hours: 4, estimated_waste_kg: 620, detected_at: minutesAgo(11),
      waste_class: 'construction_debris',
    }),
    baseIncident({
      event_id: 'evt_mock_indira_02', camera_id: 'CAM_03', severity_score: 54.1,
      vehicle_class: 'car', plate_text: 'KA01EF0042', plate_status: 'low_confidence', ocr_confidence: 0.64,
      accumulation_pct: 40, duration_hours: 3, estimated_waste_kg: 180, detected_at: minutesAgo(26),
    }),
    baseIncident({
      event_id: 'evt_mock_jaya_03', camera_id: 'CAM_06', severity_score: 28.4,
      vehicle_class: null, plate_status: 'pedestrian_no_vehicle', trigger_path: 'pedestrian_drop',
      offender_vehicle_id: null, accumulation_pct: 15, duration_hours: 1, estimated_waste_kg: 40,
      detected_at: minutesAgo(48),
    }),
    baseIncident({
      event_id: 'evt_mock_shivaji_04', camera_id: 'CAM_05', severity_score: 61.7,
      vehicle_class: 'auto_rickshaw', plate_text: 'KA03HY8812', plate_status: 'read', ocr_confidence: 0.88,
      corrected_plate: 'KA03HY8812', verification_status: 'verified', cleanup_status: 'assigned',
      accumulation_pct: 55, duration_hours: 5, estimated_waste_kg: 300, detected_at: minutesAgo(64),
    }),
    baseIncident({
      event_id: 'evt_mock_silk_05', camera_id: 'CAM_08', severity_score: 73.9,
      vehicle_class: 'tempo', plate_status: 'unreadable', verification_status: 'verified',
      cleanup_status: 'assigned', accumulation_pct: 60, duration_hours: 6, estimated_waste_kg: 520,
      detected_at: minutesAgo(92),
    }),
    baseIncident({
      event_id: 'evt_mock_kora_06', camera_id: 'CAM_04', severity_score: 33.0,
      vehicle_class: 'motorcycle', plate_text: 'KA51HB7710', plate_status: 'read', ocr_confidence: 0.83,
      verification_status: 'verified', cleanup_status: 'resolved', post_cleanup_coverage_pct: 0,
      verified_by: 'camera_ai', accumulation_pct: 20, duration_hours: 2, estimated_waste_kg: 90,
      detected_at: minutesAgo(180),
    }),
  ];
}

// ── routing (greedy stand-in for the OR-Tools solver) ──────────────
function km(a: { lat: number; lon: number }, b: { lat: number; lon: number }): number {
  const R = 6371;
  const dLat = ((b.lat - a.lat) * Math.PI) / 180;
  const dLon = ((b.lon - a.lon) * Math.PI) / 180;
  const h =
    Math.sin(dLat / 2) ** 2 +
    Math.cos((a.lat * Math.PI) / 180) * Math.cos((b.lat * Math.PI) / 180) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(h)) * ROAD_FACTOR;
}

function tourKm(points: { lat: number; lon: number }[]): number {
  let total = 0;
  let prev = DEPOT;
  for (const p of points) {
    total += km(prev, p);
    prev = p;
  }
  return total + km(prev, DEPOT);
}

function solve(incidents: Rec[]) {
  const active = incidents
    .filter((i) => i.cleanup_status !== 'resolved')
    .sort((a, b) => b.severity_score - a.severity_score);
  const buckets: Rec[][] = [[], []];
  active.forEach((inc, idx) => buckets[idx % 2].push(inc));

  const trucks = [
    { truck_id: 'TRUCK-01', truck_name: 'BBMP Compactor 01' },
    { truck_id: 'TRUCK-02', truck_name: 'BBMP Compactor 02' },
  ];
  const routes = trucks.map((t, ti) => {
    // critical first, then nearest neighbour
    const left = [...buckets[ti]];
    const ordered: Rec[] = [];
    let pos = DEPOT;
    while (left.length) {
      const crit = left.filter((x) => x.severity_tier === 'critical');
      const pool = crit.length ? crit : left;
      pool.sort((a, b) => km(pos, camById.get(a.camera_id)!) - km(pos, camById.get(b.camera_id)!));
      const next = pool[0];
      ordered.push(next);
      left.splice(left.indexOf(next), 1);
      pos = camById.get(next.camera_id)!;
    }
    let eta = 0;
    let prev = DEPOT;
    const stops = ordered.map((inc) => {
      const cam = camById.get(inc.camera_id)!;
      eta += (km(prev, cam) / SPEED_KMH) * 60 + 8;
      prev = cam;
      return {
        incident_id: inc.event_id,
        camera_id: inc.camera_id,
        location_name: cam.name,
        severity_score: inc.severity_score,
        severity_tier: inc.severity_tier,
        eta_min: Math.round(eta * 10) / 10,
        load_kg: inc.estimated_waste_kg,
      };
    });
    const pts = ordered.map((i) => camById.get(i.camera_id)!);
    const distance = tourKm(pts);
    const load = ordered.reduce((s, i) => s + i.estimated_waste_kg, 0);
    return {
      ...t,
      stops,
      distance_km: Math.round(distance * 100) / 100,
      duration_min: Math.round(((distance / SPEED_KMH) * 60 + stops.length * 8) * 10) / 10,
      load_kg: load,
      utilization_pct: Math.round((load / CAPACITY_KG) * 1000) / 10,
      polyline: [DEPOT, ...pts, DEPOT].map((p) => [p.lat, p.lon]),
    };
  });
  const total = routes.reduce((s, r) => s + r.distance_km, 0);
  return {
    routes,
    deferred: [],
    total_distance_km: Math.round(total * 100) / 100,
    total_duration_min: Math.round(routes.reduce((s, r) => s + r.duration_min, 0) * 10) / 10,
    unassigned_count: 0,
    solver_source: 'mock_greedy',
  };
}

function fixedBaselineKm(): number {
  // A fixed sweep visits every zone, split in camera order across two trucks.
  const half = Math.ceil(CAMERAS.length / 2);
  return tourKm(CAMERAS.slice(0, half)) + tourKm(CAMERAS.slice(half));
}

function summary(incidents: Rec[], routes: ReturnType<typeof solve>) {
  const active = incidents.filter((i) => i.cleanup_status !== 'resolved');
  const dyn = routes.total_distance_km;
  const fix = fixedBaselineKm();
  const r2 = (n: number) => Math.round(n * 100) / 100;
  return {
    active_incidents: active.length,
    critical_incidents: active.filter((i) => i.severity_tier === 'critical').length,
    resolved_incidents: incidents.filter((i) => i.cleanup_status === 'resolved').length,
    verification_queue: incidents.filter((i) => i.verification_status === 'awaiting_verification').length,
    dynamic_total_distance_km: r2(dyn),
    fixed_baseline_distance_km: r2(fix),
    distance_saved_pct: r2(fix > 0 ? (100 * (fix - dyn)) / fix : 0),
    dynamic_fuel_litres: r2(dyn / FUEL_KM_PER_L),
    fixed_fuel_litres: r2(fix / FUEL_KM_PER_L),
    fuel_saved_litres: r2((fix - dyn) / FUEL_KM_PER_L),
    fuel_saved_pct: r2(fix > 0 ? (100 * (fix - dyn)) / fix : 0),
  };
}

// ── HTTP helpers ───────────────────────────────────────────────────
function send(res: ServerResponse, status: number, body: unknown) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json');
  res.end(JSON.stringify(body));
}

function readBody(req: IncomingMessage): Promise<Record<string, unknown>> {
  return new Promise((resolve) => {
    let raw = '';
    req.on('data', (c) => (raw += c));
    req.on('end', () => {
      try {
        resolve(raw ? JSON.parse(raw) : {});
      } catch {
        resolve({});
      }
    });
  });
}

const MIME: Record<string, string> = { '.jpg': 'image/jpeg', '.png': 'image/png', '.mp4': 'video/mp4' };

export function mockBackend(): Plugin {
  let incidents = seed();
  let routes = solve(incidents);
  const sockets = new Set<WebSocket>();
  let midshiftSent = false;

  const broadcast = (type: string, data: unknown) => {
    const msg = JSON.stringify({ type, data, ts: new Date().toISOString() });
    sockets.forEach((s) => s.readyState === s.OPEN && s.send(msg));
  };
  const find = (id: string) => incidents.find((i) => i.event_id === id);
  const replace = (next: Rec) => {
    incidents = incidents.map((i) => (i.event_id === next.event_id ? next : i));
  };

  return {
    name: 'civicsweep-mock-backend',
    apply: 'serve',
    configureServer(server) {
      // eslint-disable-next-line no-console
      console.log('\n  [mock] CivicSweep mock backend active (dev only). Data is in memory.\n');

      server.middlewares.use(async (req, res, next) => {
        const url = new URL(req.url ?? '/', 'http://mock');
        const p = url.pathname;
        const method = req.method ?? 'GET';

        if (p.startsWith('/media/incidents/')) {
          const rel = decodeURIComponent(p.slice('/media/incidents/'.length));
          const file = path.resolve(STAGE2, rel);
          if (!file.startsWith(STAGE2) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
            res.statusCode = 404;
            return res.end();
          }
          res.setHeader('Content-Type', MIME[path.extname(file)] ?? 'application/octet-stream');
          return fs.createReadStream(file).pipe(res);
        }
        // Test hooks (mock only): drop the live feed, or repeat the latest critical detection.
        if (p === '/__mock/drop-feed' && method === 'POST') {
          sockets.forEach((s) => s.close());
          return send(res, 200, { dropped: true });
        }
        if (p === '/__mock/repeat-critical' && method === 'POST') {
          const latest = incidents.find((i) => i.severity_tier === 'critical' && i.cleanup_status !== 'resolved');
          if (latest) broadcast('incident_created', withMedia(latest));
          return send(res, 200, { repeated: latest?.event_id ?? null });
        }
        if (p === '/__mock/add-case' && method === 'POST') {
          // A second detection at a camera that already has a case (?camera=CAM_01&tier=medium).
          const q = new URL(req.url ?? '', 'http://x').searchParams;
          const camera_id = q.get('camera') ?? 'CAM_01';
          const score = q.get('tier') === 'critical' ? 81 : q.get('tier') === 'low' ? 24 : 48;
          const inc = baseIncident({
            event_id: `evt_mock_extra_${Date.now().toString(36)}`,
            camera_id,
            severity_score: score,
            detected_at: new Date().toISOString(),
          });
          incidents = [inc, ...incidents];
          routes = solve(incidents);
          broadcast('incident_created', withMedia(inc));
          broadcast('route_updated', routes);
          return send(res, 200, { added: inc.event_id });
        }
        if (!p.startsWith('/api/')) return next();

        if (p === '/api/health') return send(res, 200, { status: 'ok', mode: 'mock' });
        if (p === '/api/cameras') return send(res, 200, { cameras: CAMERAS });
        if (p === '/api/incidents' && method === 'GET') {
          return send(res, 200, { incidents: incidents.map(withMedia), count: incidents.length });
        }
        if (p === '/api/fleet/routes') return send(res, 200, { routes });
        if (p === '/api/fleet/optimize' && method === 'POST') {
          routes = solve(incidents);
          broadcast('route_updated', routes);
          return send(res, 200, { routes });
        }
        if (p === '/api/analytics/summary') return send(res, 200, summary(incidents, routes));
        if (p === '/api/analytics/benchmark') {
          if (!fs.existsSync(BENCHMARK)) return send(res, 404, { detail: 'benchmark report not generated yet' });
          return send(res, 200, JSON.parse(fs.readFileSync(BENCHMARK, 'utf-8')));
        }

        const m = p.match(/^\/api\/incidents\/([^/]+)(?:\/(verify|resolve))?$/);
        if (m) {
          const id = decodeURIComponent(m[1]);
          const inc = find(id);
          if (!inc) return send(res, 404, { detail: `incident not found: ${id}` });
          if (!m[2] && method === 'GET') return send(res, 200, { incident: withMedia(inc) });

          const body = await readBody(req);
          if (m[2] === 'verify' && method === 'POST') {
            // Mirrors backend/app.py verify_incident + db.update_verification.
            const approve = body.action === 'approve';
            const corrected = (body.corrected_plate as string | undefined) || null;
            let next: Rec = {
              ...inc,
              verification_status: approve ? 'verified' : 'rejected',
              corrected_plate: corrected ?? inc.corrected_plate ?? null,
              plate_text: corrected ?? inc.plate_text,
              verify_notes: (body.notes as string) || inc.verify_notes || null,
            };
            const dismiss = !approve && Boolean(body.dismiss_cleanup);
            if (dismiss) next = { ...next, cleanup_status: 'resolved', verified_by: 'admin' };
            replace(next);
            broadcast('incident_verified', withMedia(next));
            if (dismiss) {
              routes = solve(incidents);
              broadcast('route_updated', routes);
            }
            return send(res, 200, { incident: withMedia(next) });
          }
          if (m[2] === 'resolve' && method === 'POST') {
            const next: Rec = {
              ...inc,
              cleanup_status: 'resolved',
              post_cleanup_coverage_pct: Number(body.post_cleanup_coverage_pct ?? 0),
              verified_by: (body.verified_by as string) ?? 'admin',
            };
            replace(next);
            routes = solve(incidents);
            broadcast('incident_resolved', withMedia(next));
            broadcast('route_updated', routes);
            return send(res, 200, { incident: withMedia(next), routes });
          }
        }
        return send(res, 404, { detail: `mock: no handler for ${method} ${p}` });
      });

      // Live feed: one mid-shift critical detection 20 s after the first client connects.
      const wss = new WebSocketServer({ noServer: true });
      server.httpServer?.on('upgrade', (req, socket, head) => {
        if (!req.url?.startsWith('/ws/live')) return;
        wss.handleUpgrade(req, socket, head, (ws) => {
          sockets.add(ws);
          ws.on('close', () => sockets.delete(ws));
          if (!midshiftSent) {
            midshiftSent = true;
            setTimeout(() => {
              const inc = baseIncident({
                event_id: 'evt_mock_whitefield_07',
                camera_id: 'CAM_02',
                severity_score: 79.3,
                vehicle_class: 'truck',
                plate_text: 'KA53AB4417',
                plate_status: 'read',
                ocr_confidence: 0.86,
                accumulation_pct: 75,
                duration_hours: 0.5,
                estimated_waste_kg: 700,
                waste_class: 'mixed_dump',
                detected_at: new Date().toISOString(),
              });
              incidents = [inc, ...incidents];
              routes = solve(incidents);
              broadcast('incident_created', withMedia(inc));
              broadcast('route_updated', routes);
            }, 20_000);
          }
        });
      });
    },
  };
}
