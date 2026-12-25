"use client";
// Stage progress: how much of each lifecycle stage's checklist is covered, what is done and what is left.
// Tasks are found in the repository automatically; the team lead and members can correct them.
// They can also add their own tasks to a stage. Those are ticked by hand and never change the percentage.
import { type FormEvent, useEffect, useState } from "react";

import { api } from "@/lib/api";
import styles from "./c2.module.css";
import { STAGE_LABEL } from "./charts";
import type { CustomTask, ProgressTask, StageProgress, StageProgressRow, TaskCount, TaskMark } from "./types";

/** Sends one change to the backend. Returns the error message, or null if it was saved. */
type Send = (path: string, method: "POST" | "PUT" | "DELETE", json?: unknown) => Promise<string | null>;

const teamTasks = (c: TaskCount) => (c.total > 0 ? `, + ${c.done} of ${c.total} team tasks` : "");

function whyText(t: ProgressTask) {
  if (t.mark === "done") return "Ticked by the team";
  if (t.mark === "not_applicable") return "The team said this doesn't apply";
  if (t.mark === "not_done") return "The team said this is not finished";
  const e = t.evidence;
  if (!e) return t.visible_in_repo ? "Not found in the repository" : "Can't be seen in GitHub. Tick it if you did it";
  if (e.kind === "plan") return `From your plan (${e.found})`;
  if (!e.found) return `Found in the repository, ${e.date}`;
  if (e.kind === "path") return `Found ${e.found}, ${e.date}`;
  if (e.kind === "commit") return `Commit message "${e.found}", ${e.date}`;
  return `Found "${e.found}" in ${e.file ?? "the code"}, ${e.date}`;
}

function TaskList({ title, tasks, editable, busy, onMark }: {
  title: string;
  tasks: ProgressTask[];
  editable: boolean;
  busy: boolean;
  onMark: (task: ProgressTask, mark: TaskMark | null) => void;
}) {
  if (tasks.length === 0) return null;
  return (
    <>
      <h3 className={styles.taskGroup}>{title}</h3>
      <ul className={styles.taskList}>
        {tasks.map((t) => (
          <li key={t.id} className={styles.taskItem}>
            <span className={styles.taskIcon} aria-hidden="true">
              {t.status === "done" ? "✓" : t.status === "todo" ? "○" : "–"}
            </span>
            <div className={styles.taskBody}>
              <span className={styles.taskLabel}>{t.label}</span>
              <span className={styles.taskWhy}>{whyText(t)}</span>
              {editable && (
                <span className={styles.taskActions}>
                  {t.mark ? (
                    <button type="button" disabled={busy} onClick={() => onMark(t, null)} aria-label={`Undo the team's answer: ${t.label}`}>
                      Undo
                    </button>
                  ) : (
                    <>
                      {t.status === "done" ? (
                        <button type="button" disabled={busy} onClick={() => onMark(t, "not_done")} aria-label={`Not finished: ${t.label}`}>
                          Not finished
                        </button>
                      ) : (
                        <button type="button" disabled={busy} onClick={() => onMark(t, "done")} aria-label={`Mark as done: ${t.label}`}>
                          Mark as done
                        </button>
                      )}
                      <button type="button" disabled={busy} onClick={() => onMark(t, "not_applicable")} aria-label={`Doesn't apply: ${t.label}`}>
                        Doesn&apos;t apply
                      </button>
                    </>
                  )}
                </span>
              )}
            </div>
          </li>
        ))}
      </ul>
    </>
  );
}

function TaskNameForm({ title, initial = "", submitText, maxLength, busy, onSave, onCancel }: {
  title: string;
  initial?: string;
  submitText: string;
  maxLength: number;
  busy: boolean;
  onSave: (label: string) => Promise<string | null>;
  onCancel: () => void;
}) {
  const [label, setLabel] = useState(initial);
  const [error, setError] = useState("");
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    const problem = await onSave(label);        // when it is saved, the parent closes this form
    if (problem) setError(problem);
  };
  return (
    <form className={styles.taskForm} onSubmit={submit} onKeyDown={(e) => { if (e.key === "Escape") onCancel(); }}>
      <input autoFocus value={label} maxLength={maxLength} aria-label={title} placeholder="e.g. Get ethics approval"
        onChange={(e) => setLabel(e.target.value)} />
      <span className={styles.taskActions}>
        <button type="submit" disabled={busy || !label.trim()}>{submitText}</button>
        <button type="button" disabled={busy} onClick={onCancel}>Cancel</button>
      </span>
      {error && <p className={styles.error} role="alert">{error}</p>}
    </form>
  );
}

function CustomTasks({ row, stageName, limits, editable, busy, send }: {
  row: StageProgressRow;
  stageName: string;
  limits: StageProgress["custom_limits"];
  editable: boolean;
  busy: boolean;
  send: Send;
}) {
  const [open, setOpen] = useState<string | null>(null);        // "new", or the id of the task being renamed
  const [error, setError] = useState("");
  const tasks = row.custom_tasks;
  if (!editable && tasks.length === 0) return null;

  const save = async (...args: Parameters<Send>) => {
    setError("");
    const problem = await send(...args);
    if (!problem) setOpen(null);
    return problem;
  };
  const change = async (...args: Parameters<Send>) => setError((await save(...args)) ?? "");
  const remove = (t: CustomTask) => {
    if (window.confirm(`Delete "${t.label}" from your team's tasks?`)) void change(`/custom-tasks/${t.id}`, "DELETE");
  };

  return (
    <>
      <h3 className={styles.taskGroup}>Added by your team</h3>
      {tasks.length > 0 && (
        <ul className={styles.taskList}>
          {tasks.map((t) => (
            <li key={t.id} className={styles.taskItem}>
              <span className={styles.taskIcon} aria-hidden="true">{t.done ? "✓" : "○"}</span>
              <div className={styles.taskBody}>
                {open === t.id ? (
                  <TaskNameForm title={`New name for ${t.label}`} initial={t.label} submitText="Save" maxLength={limits.label}
                    busy={busy} onCancel={() => setOpen(null)}
                    onSave={(label) => save(`/custom-tasks/${t.id}`, "PUT", { label })} />
                ) : (
                  <>
                    <span className={styles.taskLabel}>{t.label}</span>
                    <span className={styles.taskWhy}>{t.done ? "Ticked by the team" : "Not done yet"}</span>
                    {editable && (
                      <span className={styles.taskActions}>
                        <button type="button" disabled={busy} aria-label={`${t.done ? "Not finished" : "Mark as done"}: ${t.label}`}
                          onClick={() => change(`/custom-tasks/${t.id}`, "PUT", { done: !t.done })}>
                          {t.done ? "Not finished" : "Mark as done"}
                        </button>
                        <button type="button" disabled={busy} onClick={() => setOpen(t.id)} aria-label={`Rename: ${t.label}`}>Rename</button>
                        <button type="button" disabled={busy} onClick={() => remove(t)} aria-label={`Delete: ${t.label}`}>Delete</button>
                      </span>
                    )}
                  </>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
      {error && <p className={styles.error} role="alert">{error}</p>}
      {editable && (open === "new" ? (
        <TaskNameForm title={`New task for ${stageName}`} submitText="Add" maxLength={limits.label} busy={busy}
          onCancel={() => setOpen(null)}
          onSave={(label) => save("/custom-tasks", "POST", { stage: row.stage, label })} />
      ) : tasks.length < limits.per_stage ? (
        <p className={`${styles.taskActions} ${styles.addTask}`}>
          <button type="button" disabled={busy} onClick={() => setOpen("new")} aria-label={`Add a task to ${stageName}`}>+ Add a task</button>
        </p>
      ) : (
        <p className={styles.taskWhy}>You have added the maximum of {limits.per_stage} tasks to this stage.</p>
      ))}
    </>
  );
}

function StageRow({ row, limits, send, ...actions }: {
  row: StageProgressRow;
  limits: StageProgress["custom_limits"];
  send: Send;
  editable: boolean;
  busy: boolean;
  onMark: (task: ProgressTask, mark: TaskMark | null) => void;
}) {
  const name = STAGE_LABEL[row.stage] ?? row.stage;
  const by = (status: ProgressTask["status"]) => row.tasks.filter((t) => t.status === status);
  return (
    <details className={styles.stageRow}>
      <summary>
        <span className={styles.stageHead}>
          <span className={styles.stageName}>{name}</span>
          <span className={styles.stageValue}>
            {row.percent === null ? "Doesn't apply" : <><strong>{row.percent}%</strong> · {row.done} of {row.total} tasks</>}
            {teamTasks(row.custom)}
          </span>
        </span>
        <span className={styles.track} aria-hidden="true">
          <span className={styles.fill} style={{ width: `${row.percent ?? 0}%` }} />
        </span>
      </summary>
      <TaskList title="Done" tasks={by("done")} {...actions} />
      <TaskList title="Left to reach 100%" tasks={by("todo")} {...actions} />
      <TaskList title="Doesn't apply" tasks={by("not_applicable")} {...actions} />
      <CustomTasks row={row} stageName={name} limits={limits} editable={actions.editable} busy={actions.busy} send={send} />
    </details>
  );
}

export default function StageProgressCard({ teamId, version = 0 }: { teamId: string; version?: number }) {
  const [data, setData] = useState<StageProgress | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const url = `/app/teams/${encodeURIComponent(teamId)}/behavior/progress`;

  useEffect(() => {
    let current = true;                       // ignore an answer that arrives after the team was changed
    setError("");
    setData(null);
    api<StageProgress>(url)
      .then((d) => { if (current) setData(d); })
      .catch((e: Error) => { if (current) setError(e.message); });
    return () => { current = false; };
  }, [url, version]);

  const send: Send = async (path, method, json) => {
    setBusy(true);
    setError("");
    try {
      setData(await api<StageProgress>(`${url}${path}`, { method, json }));
      return null;
    } catch (e) {
      return (e as Error).message;
    } finally {
      setBusy(false);
    }
  };
  const onMark = async (task: ProgressTask, mark: TaskMark | null) => setError((await send(`/${task.id}`, "PUT", { mark })) ?? "");

  return (
    <section className={styles.card} aria-labelledby="progress-title">
      <h2 id="progress-title" className={styles.cardTitle}>
        Stage progress{data?.checklist.status === "draft" && <span className={styles.draft}>Draft checklist</span>}
      </h2>
      <p className={styles.cardNote}>
        How much of each stage&apos;s task checklist is covered, over the whole project. Open a stage to see what is done
        and what is left. It shows that a task was worked on, not how well it was done.
        {data?.editable && " You can add your own tasks to a stage. They are counted separately and don't change the percentage."}
      </p>
      {error && <p className={styles.error} role="alert">{error}</p>}
      {!data && !error && <p className={styles.cardNote}>Loading…</p>}
      {data && (
        <div aria-busy={busy}>
          {data.overall.percent !== null && (
            <p className={styles.overall}>
              Whole project: <strong>{data.overall.percent}%</strong> ({data.overall.done} of {data.overall.total} tasks){teamTasks(data.overall.custom)}
            </p>
          )}
          {data.stages.map((row) => (
            <StageRow key={row.stage} row={row} editable={data.editable} busy={busy} onMark={onMark} limits={data.custom_limits} send={send} />
          ))}
          <p className={styles.why}>Checklist based on {data.checklist.source}.</p>
        </div>
      )}
    </section>
  );
}
