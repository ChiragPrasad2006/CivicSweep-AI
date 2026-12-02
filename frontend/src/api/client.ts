import type {
  AnalyticsSummary,
  BenchmarkReport,
  CameraZone,
  FleetRoutes,
  Incident,
  ResolvePayload,
  VerifyPayload,
} from '../types';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, '') ?? '';

export function resolveApiUrl(path: string): string {
  if (!path) return '';
  if (path.startsWith('http://') || path.startsWith('https://')) return path;
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${API_BASE}${normalized}`;
}

export function resolveMediaUrl(path: string | null | undefined): string | null {
  if (!path) return null;
  return resolveApiUrl(path);
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(resolveApiUrl(path), {
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body?.detail) detail = body.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export async function fetchCameras(): Promise<CameraZone[]> {
  const data = await requestJson<{ cameras: CameraZone[] }>('/api/cameras');
  return data.cameras;
}

export async function fetchIncidents(): Promise<Incident[]> {
  const data = await requestJson<{ incidents: Incident[]; count: number }>('/api/incidents');
  return data.incidents;
}

export async function fetchIncidentDetail(eventId: string): Promise<Incident> {
  const data = await requestJson<{ incident: Incident }>(`/api/incidents/${encodeURIComponent(eventId)}`);
  return data.incident;
}

export async function verifyIncident(eventId: string, payload: VerifyPayload): Promise<Incident> {
  const data = await requestJson<{ incident: Incident }>(
    `/api/incidents/${encodeURIComponent(eventId)}/verify`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  );
  return data.incident;
}

export async function resolveIncident(
  eventId: string,
  payload: ResolvePayload,
): Promise<{ incident: Incident; routes: FleetRoutes }> {
  return requestJson<{ incident: Incident; routes: FleetRoutes }>(
    `/api/incidents/${encodeURIComponent(eventId)}/resolve`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  );
}

export async function fetchFleetRoutes(): Promise<FleetRoutes | null> {
  try {
    const data = await requestJson<{ routes: FleetRoutes }>('/api/fleet/routes');
    return data.routes;
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      return null;
    }
    throw err;
  }
}

export async function optimizeFleetRoutes(): Promise<FleetRoutes> {
  const data = await requestJson<{ routes: FleetRoutes }>('/api/fleet/optimize', {
    method: 'POST',
  });
  return data.routes;
}

export async function fetchAnalyticsSummary(): Promise<AnalyticsSummary> {
  return requestJson<AnalyticsSummary>('/api/analytics/summary');
}

export async function fetchBenchmarkReport(): Promise<BenchmarkReport | null> {
  try {
    return await requestJson<BenchmarkReport>('/api/analytics/benchmark');
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      return null;
    }
    throw err;
  }
}
