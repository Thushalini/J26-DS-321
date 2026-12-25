// Shapes of the JSON returned by the Component 2 API (/c2/teams/{team_id}/summary)

export type Severity = "none" | "minor" | "moderate" | "significant" | "no_plan" | "no_evidence" | "unknown";

// followed / extended = still on plan; replaced = the planned value was dropped for something else
export type DriftState = "followed" | "extended" | "replaced" | "no_plan" | "no_evidence";

export interface DriftDimension {
  dimension: "target" | "algorithm" | "metric";
  planned: string | null;
  seen_top: string | null;
  drift_score: number | null;
  severity: Severity;
  explanation: string;
  state?: DriftState | null;       // null / missing: analysed before contract 1.4, sync again
  state_reason?: string | null;    // explains the state; `explanation` explains the score
  departed_at?: string | null;     // replaced only: first commit after the plan was last used
  part?: string | null;      // multi-model projects: which part this result comes from (null = whole project)
}

export interface DriftPart {
  part: string;
  dimensions: DriftDimension[];
}

export interface Member {
  member_id: string;
  stage_mix: Record<string, number>;
  chat: { participation: number; responsiveness: number; social_impact: number };
  dominant_role: string | null;
  role_trend: { week: string; dominant: string | null }[];
}

export interface Summary {
  team_id: string;
  generated_at: string;
  window: { start: string; end: string };
  stage_breakdown: Record<string, number>;
  lagging_stages: string[];
  drift: { overall_severity: Severity; overall_state?: DriftState | null; dimensions: DriftDimension[]; parts?: DriftPart[] };
  members: Member[];
}

export type TaskMark = "done" | "not_done" | "not_applicable";

export interface ProgressTask {
  id: string;
  label: string;
  source: string;                  // section and task name in the paper the checklist comes from
  status: "done" | "todo" | "not_applicable";
  mark: TaskMark | null;           // the team's own answer; null = found (or not) automatically
  evidence: { found: string | null; file: string | null; date: string | null; kind: "code" | "commit" | "path" | "plan" } | null;
  visible_in_repo: boolean;        // false: only the team can confirm this task
}

/** A task the team added to a stage. Ticked by hand; never part of the percentage. */
export interface CustomTask {
  id: string;
  label: string;
  done: boolean;
}

export interface TaskCount {
  done: number;
  total: number;
}

export interface StageProgressRow {
  stage: string;
  done: number;
  total: number;
  percent: number | null;          // null: no task of this stage applies
  tasks: ProgressTask[];
  custom: TaskCount;
  custom_tasks: CustomTask[];
}

export interface StageProgress {
  checklist: { status: string; source: string };
  overall: { done: number; total: number; percent: number | null; custom: TaskCount };
  custom_limits: { per_stage: number; label: number };
  stages: StageProgressRow[];
  editable: boolean;
}

export interface TeamInfo {
  team_id: string;
  activities: number;
  first_activity: string;
  last_activity: string;
}

export interface WindowMember {
  member_id: string;
  code_items: number;
  chat_items: number;
  combined_mix: Record<string, number>;
  code_mix: Record<string, number>;
  chat_mix: Record<string, number>;
  main_roles: string[];
  evidence: "none" | "low" | "ok";
  last_active: string | null;        // latest commit / notebook edit / chat message, any time
}

export interface WindowRoles {
  team_id: string;
  window: "3d" | "7d" | "30d" | "all";
  start: string;
  end: string;
  chat_weight: number;
  members: WindowMember[];
}