import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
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
import { AppHeader } from './components/AppHeader';
import { BengaluruMap } from './components/BengaluruMap';
import { CaseQueue } from './components/CaseQueue';
import { CctvZonesView } from './components/CctvZonesView';
import { addAlert, CriticalAlertBanner, type CriticalAlert } from './components/CriticalAlertBanner';
import { FleetStrip } from './components/FleetStrip';
import { CaseInspector, describeError } from './components/inspector/CaseInspector';
import { KpiStrip } from './components/KpiStrip';
import { RoutingAnalyticsView } from './components/RoutingAnalyticsView';
import { ToastStack } from './components/ToastStack';
import { useCaseShortcuts } from './hooks/useCaseShortcuts';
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
import { alertCaseId, sortQueue } from './utils/caseStage';
import { filterIncidents, upsertIncident } from './utils/format';

const FILTER_IDS: IncidentFilter[] = ['awaiting_verification', 'critical', 'resolved', 'all'];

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
  const [loadedOnce, setLoadedOnce] = useState(false);
  const loadedOnceRef = useRef(false);
  loadedOnceRef.current = loadedOnce;
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [alerts, setAlerts] = useState<CriticalAlert[]>([]);

  const camerasRef = useRef<CameraZone[]>([]);
  camerasRef.current = cameras;
  const inspectorRef = useRef<HTMLDivElement | null>(null);
  // Cases whose critical alert was acknowledged or opened; repeats from the feed stay quiet.
  const ackedCaseIds = useRef(new Set<string>());

  // Re-render every 15 s so "detected 3 min ago" stays true while nothing else changes.
  const [, setClock] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => setClock((n) => n + 1), 15_000);
    return () => window.clearInterval(id);
  }, []);

  // Info and success auto-dismiss. Critical alerts persist in the banner until acknowledged.
  const pushToast = useCallback((title: string, detail: string, tone: ToastItem['tone'] = 'info') => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    if (tone === 'critical') {
      setAlerts((prev) =>
        addAlert(prev, { id, title, detail, caseId: alertCaseId(detail), ts: Date.now() }, ackedCaseIds.current),
      );
      return;
    }
    setToasts((prev) => [{ id, title, detail, tone, ts: Date.now() }, ...prev].slice(0, 4));
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 6000);
  }, []);

  const refreshSummary = useCallback(async () => {
    try {
      const next = await fetchAnalyticsSummary();
      setSummary(next);
      setLastUpdated(new Date());
    } catch {
      // keep the last summary; the header shows when it was taken
    }
  }, []);

  const loadAll = useCallback(async () => {
    setRefreshing(true);
    setErrorMsg(null);
    try {
      // Routes, figures and the benchmark are extras: if one fails, the cases still load
      // and that panel keeps its last value.
      const extras = Promise.allSettled([fetchFleetRoutes(), fetchAnalyticsSummary(), fetchBenchmarkReport()]);
      const core = Promise.all([fetchCameras(), fetchIncidents()]);
      const [[cams, incs], [extraRoutes, extraSum, extraBench]] = await Promise.all([core, extras]);
      setCameras(cams);
      setIncidents(incs);
      // The open case keeps its detail (media links), but its status must match the fresh list.
      setSelectedDetail((prev) => {
        const fresh = prev && incs.find((i) => i.event_id === prev.event_id);
        return fresh ? { ...prev, ...fresh } : prev;
      });
      if (extraRoutes.status === 'fulfilled') setFleetRoutes(extraRoutes.value);
      if (extraBench.status === 'fulfilled') setBenchmark(extraBench.value);
      if (extraSum.status === 'fulfilled') {
        setSummary(extraSum.value);
        setLastUpdated(new Date());
      }
    } catch (err) {
      setErrorMsg(describeError(err));
    } finally {
      setRefreshing(false);
      setLoadedOnce(true);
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

  // Events sent while the feed was down are lost; reload everything when it comes back.
  const feedDropped = useRef(false);
  useEffect(() => {
    if (wsStatus === 'live' && feedDropped.current) {
      feedDropped.current = false;
      if (loadedOnceRef.current) void loadAll();
    }
  }, [wsStatus, loadAll]);
  // Only a drop after a live connection counts; the first connect follows the initial load.
  const everLive = useRef(false);
  if (wsStatus === 'live') everLive.current = true;
  else if (everLive.current) feedDropped.current = true;

  const handleOptimize = async () => {
    setOptimizing(true);
    try {
      const next = await optimizeFleetRoutes();
      setFleetRoutes(next);
      await refreshSummary();
      // With the live feed up, its "Fleet routes recalculated" note already confirms this.
      if (wsStatus !== 'live') {
        pushToast('Routes re-optimised', `${next.total_distance_km.toFixed(1)} km planned across both trucks`, 'success');
      }
    } catch (err) {
      pushToast('Routes not re-optimised', `${describeError(err)}. Try again.`, 'critical');
    } finally {
      setOptimizing(false);
    }
  };

  // Errors propagate to the inspector, which shows them next to the decision.
  const handleVerify = async (eventId: string, payload: VerifyPayload) => {
    const updated = await verifyIncident(eventId, payload);
    setIncidents((prev) => upsertIncident(prev, updated));
    setSelectedDetail(updated);
    // Cancelling the cleanup re-plans routes, but the verify response doesn't carry them.
    if (payload.dismiss_cleanup) {
      try {
        setFleetRoutes(await fetchFleetRoutes());
      } catch {
        // the live feed or the next refresh brings them
      }
    }
    await refreshSummary();
    pushToast(
      payload.action === 'approve' ? 'Enforcement approved' : 'Enforcement rejected',
      `Case ${eventId} ${payload.action === 'approve' ? 'is dispatched for cleanup' : 'closed with no enforcement'}.`,
      payload.action === 'approve' ? 'success' : 'info',
    );
  };

  const handleResolve = async (eventId: string, payload: ResolvePayload) => {
    const res = await resolveIncident(eventId, payload);
    setIncidents((prev) => upsertIncident(prev, res.incident));
    setSelectedDetail(res.incident);
    setFleetRoutes(res.routes);
    await refreshSummary();
    // With the live feed up, its "Cleanup verified" note already confirms this.
    if (wsStatus !== 'live') {
      pushToast('Marked cleared', `Case ${eventId} is cleared and truck routes are updated.`, 'success');
    }
  };

  const activeIncident =
    selectedDetail && selectedDetail.event_id === selectedIncidentId
      ? selectedDetail
      : incidents.find((i) => i.event_id === selectedIncidentId) ?? null;

  const cameraMap = useMemo(() => new Map(cameras.map((c) => [c.camera_id, c])), [cameras]);

  // Queue: filtered, then lifecycle order. J/K walk exactly this list.
  const visibleCases = useMemo(() => sortQueue(filterIncidents(incidents, filter)), [incidents, filter]);
  const visibleCasesRef = useRef(visibleCases);
  visibleCasesRef.current = visibleCases;
  const counts = useMemo(
    () =>
      Object.fromEntries(FILTER_IDS.map((f) => [f, filterIncidents(incidents, f).length])) as Record<
        IncidentFilter,
        number
      >,
    [incidents],
  );

  const pulsingIds = useMemo(
    () => new Set(alerts.map((a) => a.caseId).filter((x): x is string => Boolean(x))),
    [alerts],
  );

  const acknowledge = useCallback((alertId: string) => {
    setAlerts((prev) => {
      const caseId = prev.find((a) => a.id === alertId)?.caseId;
      if (caseId) ackedCaseIds.current.add(caseId);
      return prev.filter((a) => a.id !== alertId);
    });
  }, []);

  const acknowledgeAll = useCallback(() => {
    setAlerts((prev) => {
      for (const a of prev) if (a.caseId) ackedCaseIds.current.add(a.caseId);
      return [];
    });
  }, []);

  const selectCase = useCallback((eventId: string) => {
    setSelectedIncidentId(eventId);
    // Opening a case is how an operator sees it: that acknowledges its alert.
    ackedCaseIds.current.add(eventId);
    setAlerts((prev) => prev.filter((a) => a.caseId !== eventId));
  }, []);

  // A case opened from the banner, map or zones table may be hidden by the queue filter.
  // Show it, so the open case is always highlighted in the list. (Only on open: a case that
  // leaves the filter after a decision, e.g. approved under "Review", stays put.)
  useEffect(() => {
    if (selectedIncidentId && !visibleCasesRef.current.some((c) => c.event_id === selectedIncidentId)) {
      setFilter('all');
    }
  }, [selectedIncidentId]);

  const step = (dir: 1 | -1) => {
    if (activeTab !== 'map' || visibleCases.length === 0) return;
    const idx = visibleCases.findIndex((c) => c.event_id === selectedIncidentId);
    const next = idx === -1 ? (dir === 1 ? 0 : visibleCases.length - 1) : idx + dir;
    if (next < 0 || next >= visibleCases.length) return;
    selectCase(visibleCases[next].event_id);
  };

  useCaseShortcuts({ onNext: () => step(1), onPrevious: () => step(-1) });

  // On phones the inspector stacks below the map; bring it into view when a case opens.
  const openId = activeTab === 'map' ? selectedIncidentId : null;
  useEffect(() => {
    if (!openId || !window.matchMedia('(max-width: 767px)').matches) return;
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    requestAnimationFrame(() => inspectorRef.current?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' }));
  }, [openId]);

  const inspectorOpen = activeTab === 'map' && activeIncident !== null;
  const commandCols = inspectorOpen
    ? 'md:grid-cols-[280px_minmax(0,1fr)] xl:grid-cols-[300px_minmax(0,1fr)_380px] min-[1800px]:grid-cols-[340px_minmax(0,1fr)_440px]'
    : 'md:grid-cols-[280px_minmax(0,1fr)] xl:grid-cols-[300px_minmax(0,1fr)] min-[1800px]:grid-cols-[340px_minmax(0,1fr)]';

  return (
    <div className="flex h-full flex-col bg-paper text-ink">
      <AppHeader
        activeTab={activeTab}
        onTabChange={setActiveTab}
        wsStatus={wsStatus}
        optimizing={optimizing}
        refreshing={refreshing}
        onOptimize={handleOptimize}
        onRefresh={loadAll}
      />
      <KpiStrip summary={summary} benchmark={benchmark} live={wsStatus === 'live'} lastUpdated={lastUpdated} />

      <CriticalAlertBanner
        alerts={alerts}
        incidents={incidents}
        cameras={cameras}
        onOpenCase={(a) => {
          if (a.caseId) {
            setActiveTab('map');
            selectCase(a.caseId);
          }
          acknowledge(a.id);
        }}
        onAcknowledge={acknowledge}
        onAcknowledgeAll={acknowledgeAll}
      />

      {errorMsg && (
        <div role="alert" className="flex flex-wrap items-center gap-3 border-b border-rule border-l-[6px] border-l-ink bg-surface px-4 py-2">
          <p className="min-w-0 flex-1">
            <span className="font-semibold">Can't reach the CivicSweep server.</span>{' '}
            <span className="text-ink-muted">
              {loadedOnce && incidents.length > 0 ? 'Showing the last data received. ' : ''}
              Reason: {errorMsg}.
            </span>
          </p>
          <button type="button" className="btn" onClick={loadAll} disabled={refreshing}>
            {refreshing ? 'Retrying…' : 'Retry'}
          </button>
        </div>
      )}

      <main className="min-h-0 flex-1 overflow-y-auto md:overflow-hidden">
        {activeTab === 'map' && (
          <div className={`relative flex flex-col md:grid md:h-full md:grid-rows-[minmax(0,1fr)] ${commandCols}`}>
            <div className="h-[40vh] border-b border-rule md:h-auto md:min-h-0 md:border-b-0 md:border-r">
              <CaseQueue
                cases={visibleCases}
                counts={counts}
                cameras={cameras}
                filter={filter}
                onFilterChange={setFilter}
                selectedId={selectedIncidentId}
                onSelect={selectCase}
                loading={refreshing || !loadedOnce}
                hasAnyCases={incidents.length > 0}
                loadFailed={Boolean(errorMsg)}
                pulsingIds={pulsingIds}
              />
            </div>

            <div className="flex h-[60vh] min-h-0 flex-col md:h-auto">
              <div className="relative min-h-0 flex-1">
                <BengaluruMap
                  cameras={cameras}
                  incidents={incidents}
                  fleetRoutes={fleetRoutes}
                  selectedIncidentId={selectedIncidentId}
                  onSelectIncident={selectCase}
                  pulsingIds={pulsingIds}
                />
                {!activeIncident && incidents.length > 0 && (
                  <p className="pointer-events-none absolute left-1/2 top-3 z-[400] hidden -translate-x-1/2 whitespace-nowrap rounded-case md:block border border-rule bg-surface px-3 py-1.5 text-meta text-ink-muted">
                    Select a case from the list or the map. J and K move through the list.
                  </p>
                )}
              </div>
              <FleetStrip fleetRoutes={fleetRoutes} onSelectIncident={selectCase} />
            </div>

            {activeIncident && (
              <div ref={inspectorRef} className="border-t border-rule md:absolute md:min-h-0 md:inset-y-0 md:right-0 md:z-[500] md:w-[400px] md:border-l md:border-t-0 md:shadow-[-4px_0_16px_rgba(23,35,59,0.12)] xl:static xl:z-auto xl:w-auto xl:shadow-none">
                <CaseInspector
                  key={activeIncident.event_id}
                  incident={activeIncident}
                  camera={cameraMap.get(activeIncident.camera_id)}
                  onClose={() => {
                    const id = activeIncident.event_id;
                    setSelectedIncidentId(null);
                    // Keyboard users keep their place: focus returns to the case's row.
                    requestAnimationFrame(() =>
                      document.querySelector<HTMLButtonElement>(`[data-case="${CSS.escape(id)}"] button`)?.focus(),
                    );
                  }}
                  onVerify={handleVerify}
                  onResolve={handleResolve}
                />
              </div>
            )}
          </div>
        )}

        {activeTab === 'zones' && (
          <CctvZonesView
            cameras={cameras}
            incidents={incidents}
            loading={!loadedOnce}
            onInspectIncident={(id) => {
              selectCase(id);
              setActiveTab('map');
            }}
          />
        )}

        {activeTab === 'analytics' && <RoutingAnalyticsView benchmark={benchmark} summary={summary} loading={!loadedOnce} />}
      </main>

      <ToastStack toasts={toasts} onDismiss={(id) => setToasts((prev) => prev.filter((t) => t.id !== id))} />
    </div>
  );
}

export default App;
