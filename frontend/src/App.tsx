import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, Bell, CheckCircle2, X } from 'lucide-react';
import {
  fetchAnalyticsSummary,
  fetchBenchmarkReport,
  fetchCameras,
  fetchFleetRoutes,
  fetchIncidentDetail,
  fetchIncidents,
  optimizeFleetRoutes,
  resolveIncident,
  verifyIncident,
} from './api/client';
import { BengaluruMap } from './components/BengaluruMap';
import { CctvZonesView } from './components/CctvZonesView';
import { CommandHeader } from './components/CommandHeader';
import { FleetPanel } from './components/FleetPanel';
import { IncidentInspector } from './components/IncidentInspector';
import { IncidentQueue } from './components/IncidentQueue';
import { RoutingAnalyticsView } from './components/RoutingAnalyticsView';
import { useLiveSocket } from './hooks/useLiveSocket';
import type {
  AnalyticsSummary,
  BenchmarkReport,
  CameraZone,
  DashboardTab,
  FleetRoutes,
  Incident,
  IncidentFilter,
  ResolvePayload,
  ToastItem,
  VerifyPayload,
  WsMessage,
} from './types';
import { upsertIncident } from './utils/format';

export function App() {
  const [activeTab, setActiveTab] = useState<DashboardTab>('map');
  const [cameras, setCameras] = useState<CameraZone[]>([]);
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [fleetRoutes, setFleetRoutes] = useState<FleetRoutes | null>(null);
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkReport | null>(null);

  const [filter, setFilter] = useState<IncidentFilter>('all');
  const [selectedIncidentId, setSelectedIncidentId] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<Incident | null>(null);

  const [optimizing, setOptimizing] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const camerasRef = useRef<CameraZone[]>([]);
  camerasRef.current = cameras;

  const pushToast = useCallback((title: string, detail: string, tone: ToastItem['tone'] = 'info') => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [{ id, title, detail, tone, ts: Date.now() }, ...prev].slice(0, 4));
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 6000);
  }, []);

  const refreshSummary = useCallback(async () => {
    try {
      const next = await fetchAnalyticsSummary();
      setSummary(next);
    } catch {
      // ignore transient summary refresh error
    }
  }, []);

  const loadAll = useCallback(async () => {
    setRefreshing(true);
    setErrorMsg(null);
    try {
      const [cams, incs, routes, sum, bench] = await Promise.all([
        fetchCameras(),
        fetchIncidents(),
        fetchFleetRoutes(),
        fetchAnalyticsSummary(),
        fetchBenchmarkReport(),
      ]);
      setCameras(cams);
      setIncidents(incs);
      setFleetRoutes(routes);
      setSummary(sum);
      setBenchmark(bench);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to connect to CivicSweep backend');
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  // Load full detail (with media_urls) whenever an incident is selected
  useEffect(() => {
    if (!selectedIncidentId) {
      setSelectedDetail(null);
      return;
    }
    let cancelled = false;
    fetchIncidentDetail(selectedIncidentId)
      .then((detail) => {
        if (!cancelled) {
          setSelectedDetail(detail);
          setIncidents((prev) => upsertIncident(prev, detail));
        }
      })
      .catch(() => {
        // fall back to list item if detail fetch fails
      });
    return () => {
      cancelled = true;
    };
  }, [selectedIncidentId]);

  const handleWsMessage = useCallback(
    (msg: WsMessage) => {
      if (msg.type === 'incident_created') {
        const inc = msg.data as Incident;
        setIncidents((prev) => upsertIncident(prev, inc));
        const camName =
          camerasRef.current.find((c) => c.camera_id === inc.camera_id)?.name ?? inc.camera_id;
        pushToast(
          `${inc.severity_tier.toUpperCase()} dump detected at ${camName}`,
          `Event ${inc.event_id} · Severity ${Math.round(inc.severity_score)}/100`,
          inc.severity_tier === 'critical' ? 'critical' : 'info',
        );
        void refreshSummary();
      } else if (msg.type === 'incident_verified') {
        const inc = msg.data as Incident;
        setIncidents((prev) => upsertIncident(prev, inc));
        if (selectedIncidentId === inc.event_id) {
          setSelectedDetail(inc);
        }
        void refreshSummary();
      } else if (msg.type === 'incident_resolved') {
        const inc = msg.data as Incident;
        setIncidents((prev) => upsertIncident(prev, inc));
        if (selectedIncidentId === inc.event_id) {
          setSelectedDetail(inc);
        }
        pushToast('Cleanup verified', `Incident ${inc.event_id} marked resolved`, 'success');
        void refreshSummary();
      } else if (msg.type === 'route_updated') {
        const nextRoutes = msg.data as FleetRoutes;
        setFleetRoutes(nextRoutes);
        const totalStops = nextRoutes.routes.reduce((acc, r) => acc + r.stops.length, 0);
        pushToast(
          'Fleet routes recalculated',
          `${totalStops} active stops · ${nextRoutes.total_distance_km.toFixed(1)} km total`,
          'info',
        );
        void refreshSummary();
      }
    },
    [pushToast, refreshSummary, selectedIncidentId],
  );

  const wsStatus = useLiveSocket(handleWsMessage);

  const handleOptimize = async () => {
    setOptimizing(true);
    try {
      const next = await optimizeFleetRoutes();
      setFleetRoutes(next);
      await refreshSummary();
      pushToast('Fleet re-optimized', `${next.total_distance_km.toFixed(1)} km planned`, 'success');
    } catch (err) {
      pushToast('Optimization failed', err instanceof Error ? err.message : 'Unknown error', 'critical');
    } finally {
      setOptimizing(false);
    }
  };

  const handleVerify = async (eventId: string, payload: VerifyPayload) => {
    const updated = await verifyIncident(eventId, payload);
    setIncidents((prev) => upsertIncident(prev, updated));
    setSelectedDetail(updated);
    await refreshSummary();
    pushToast(
      payload.action === 'approve' ? 'Enforcement approved' : 'Plate rejected',
      `Incident ${eventId} updated`,
      payload.action === 'approve' ? 'success' : 'info',
    );
  };

  const handleResolve = async (eventId: string, payload: ResolvePayload) => {
    const res = await resolveIncident(eventId, payload);
    setIncidents((prev) => upsertIncident(prev, res.incident));
    setSelectedDetail(res.incident);
    setFleetRoutes(res.routes);
    await refreshSummary();
    pushToast('Incident resolved', `${eventId} cleared & routes updated`, 'success');
  };

  const activeIncident =
    selectedDetail && selectedDetail.event_id === selectedIncidentId
      ? selectedDetail
      : incidents.find((i) => i.event_id === selectedIncidentId) ?? null;

  const cameraMap = new Map(cameras.map((c) => [c.camera_id, c]));

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <CommandHeader
        activeTab={activeTab}
        onTabChange={setActiveTab}
        wsStatus={wsStatus}
        summary={summary}
        benchmark={benchmark}
        optimizing={optimizing}
        refreshing={refreshing}
        onOptimize={handleOptimize}
        onRefresh={loadAll}
      />

      {errorMsg && (
        <div className="mx-auto mt-3 flex max-w-[1920px] items-center justify-between gap-3 px-4">
          <div className="flex w-full items-center justify-between rounded-xl border border-rose-500/40 bg-rose-500/15 px-4 py-2.5 text-xs text-rose-200">
            <span className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 text-rose-400" />
              Backend connection error: {errorMsg}
            </span>
            <button
              type="button"
              onClick={loadAll}
              className="rounded-lg bg-rose-500/25 px-2.5 py-1 font-semibold hover:bg-rose-500/40"
            >
              Retry
            </button>
          </div>
        </div>
      )}

      {activeTab === 'map' && (
        <main className="mx-auto grid max-w-[1920px] grid-cols-1 gap-4 p-4 xl:grid-cols-12">
          {/* Left/Main Map + Fleet Dispatch */}
          <div className="flex flex-col gap-4 xl:col-span-8">
            <div className="h-[520px] xl:h-[580px]">
              <BengaluruMap
                cameras={cameras}
                incidents={incidents}
                fleetRoutes={fleetRoutes}
                selectedIncidentId={selectedIncidentId}
                onSelectIncident={(id) => setSelectedIncidentId(id)}
              />
            </div>
            <FleetPanel
              fleetRoutes={fleetRoutes}
              onSelectIncident={(id) => setSelectedIncidentId(id)}
            />
          </div>

          {/* Right Sidebar: Incident Queue or Inspector */}
          <div className="xl:col-span-4">
            {activeIncident ? (
              <IncidentInspector
                incident={activeIncident}
                camera={cameraMap.get(activeIncident.camera_id)}
                onClose={() => setSelectedIncidentId(null)}
                onVerify={handleVerify}
                onResolve={handleResolve}
              />
            ) : (
              <div className="h-[740px]">
                <IncidentQueue
                  incidents={incidents}
                  cameras={cameras}
                  filter={filter}
                  onFilterChange={setFilter}
                  selectedIncidentId={selectedIncidentId}
                  onSelectIncident={(id) => setSelectedIncidentId(id)}
                />
              </div>
            )}
          </div>
        </main>
      )}

      {activeTab === 'zones' && (
        <CctvZonesView
          cameras={cameras}
          incidents={incidents}
          onInspectIncident={(id) => {
            setSelectedIncidentId(id);
            setActiveTab('map');
          }}
        />
      )}

      {activeTab === 'analytics' && (
        <RoutingAnalyticsView benchmark={benchmark} summary={summary} />
      )}

      {/* Live Toast Stack */}
      <div className="pointer-events-none fixed bottom-4 right-4 z-[1000] flex w-80 flex-col gap-2">
        {toasts.map((toast) => (
          <div
            key={toast.id}
            className={`pointer-events-auto flex items-start justify-between gap-2 rounded-xl border p-3 shadow-xl backdrop-blur ${
              toast.tone === 'critical'
                ? 'border-rose-500/50 bg-slate-900/95 text-rose-100'
                : toast.tone === 'success'
                  ? 'border-emerald-500/40 bg-slate-900/95 text-emerald-100'
                  : 'border-cyan-500/40 bg-slate-900/95 text-slate-100'
            }`}
          >
            <div className="flex items-start gap-2">
              {toast.tone === 'success' ? (
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
              ) : (
                <Bell
                  className={`mt-0.5 h-4 w-4 shrink-0 ${
                    toast.tone === 'critical' ? 'text-rose-400' : 'text-cyan-400'
                  }`}
                />
              )}
              <div>
                <div className="text-xs font-bold">{toast.title}</div>
                <div className="mt-0.5 text-[11px] text-slate-300">{toast.detail}</div>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setToasts((prev) => prev.filter((t) => t.id !== toast.id))}
              className="text-slate-400 hover:text-slate-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}

export default App;
