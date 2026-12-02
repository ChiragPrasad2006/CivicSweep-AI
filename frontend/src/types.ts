export type SeverityTier = 'critical' | 'medium' | 'low';
export type VerificationStatus = 'awaiting_verification' | 'verified' | 'rejected';
export type CleanupStatus = 'queued' | 'assigned' | 'resolved';

export interface CameraZone {
  camera_id: string;
  name: string;
  lat: number;
  lon: number;
  zone_type: string;
  default_env_risk: number;
  default_obstruction: number;
  roi_polygon: number[][];
}

export interface MediaUrls {
  masked_keyframes: Record<string, string>;
  clip: string | null;
  best_plate_crop: string | null;
  plate_crops_dir: string | null;
}

export interface Incident {
  event_id: string;
  camera_id: string;
  trigger_path: string | null;
  offender_vehicle_id: string | null;
  vehicle_class: string | null;
  waste_class: string | null;
  stage1_confidence: number | null;
  plate_text: string | null;
  plate_status: string | null;
  ocr_confidence: number | null;
  accumulation_pct: number;
  duration_hours: number;
  env_risk: number;
  obstruction: number;
  severity_score: number;
  severity_tier: SeverityTier;
  estimated_waste_kg: number;
  verification_status: VerificationStatus;
  cleanup_status: CleanupStatus;
  corrected_plate?: string | null;
  verify_notes?: string | null;
  post_cleanup_coverage_pct?: number | null;
  verified_by?: string | null;
  masked_keyframes: Record<string, string>;
  selected_crops: string[];
  clip_buffer_mp4: string | null;
  best_plate_crop: string | null;
  detected_at: string;
  created_at: string;
  media_urls?: MediaUrls;
}

export interface RouteStop {
  incident_id: string;
  camera_id: string;
  location_name: string;
  severity_score: number;
  severity_tier: SeverityTier;
  eta_min: number;
  load_kg: number;
}

export interface TruckRoute {
  truck_id: string;
  truck_name: string;
  stops: RouteStop[];
  distance_km: number;
  duration_min: number;
  load_kg: number;
  utilization_pct: number;
  polyline: [number, number][];
}

export interface FleetRoutes {
  routes: TruckRoute[];
  deferred: string[];
  total_distance_km: number;
  total_duration_min: number;
  unassigned_count: number;
  solver_source: string;
}

export interface AnalyticsSummary {
  active_incidents: number;
  critical_incidents: number;
  resolved_incidents: number;
  verification_queue: number;
  dynamic_total_distance_km: number;
  fixed_baseline_distance_km: number;
  distance_saved_pct: number;
  dynamic_fuel_litres: number;
  fixed_fuel_litres: number;
  fuel_saved_litres: number;
  fuel_saved_pct: number;
}

export interface BenchmarkReport {
  generated_at: string;
  scenario: {
    zones: number;
    trucks: string[];
    truck_capacity_kg: number;
    initial_incidents: string[];
    midshift_new_critical: string;
    clean_zones_skipped: string[];
  };
  fixed_total_distance_km: number;
  dynamic_total_distance_km: number;
  distance_reduction_pct: number;
  fixed_fuel_litres: number;
  dynamic_fuel_litres: number;
  fuel_saved_litres: number;
  fuel_saved_pct: number;
  fixed_avg_critical_clear_min: number;
  dynamic_avg_critical_clear_min: number;
  critical_time_saved_pct: number;
  unnecessary_stops_avoided: number;
  fixed_critical_within_60min_pct: number;
  dynamic_critical_within_60min_pct: number;
  solver_source: string;
}

export interface VerifyPayload {
  action: 'approve' | 'reject';
  corrected_plate?: string;
  notes?: string;
  dismiss_cleanup?: boolean;
}

export interface ResolvePayload {
  post_cleanup_coverage_pct: number;
  verified_by: 'camera_ai' | 'admin';
}

export type WsEventType =
  | 'incident_created'
  | 'incident_verified'
  | 'incident_resolved'
  | 'route_updated';

export interface WsMessage<T = unknown> {
  type: WsEventType;
  data: T;
  ts: string;
}

export type IncidentFilter = 'all' | 'awaiting_verification' | 'critical' | 'resolved';
export type DashboardTab = 'map' | 'zones' | 'analytics';

export interface ToastItem {
  id: string;
  title: string;
  detail: string;
  tone: 'critical' | 'info' | 'success';
  ts: number;
}
