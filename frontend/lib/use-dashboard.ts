"use client";

import { useEffect, useState } from "react";
import type { DrawAudit, Eda, Evaluation, SeasonData, SeasonModel } from "./types";

export type View = "fixtures" | "evaluation" | "eda" | "method";
export type Scope = "upcoming" | "results";

async function optional<T>(url: string, signal: AbortSignal): Promise<T | null> {
  const response = await fetch(url, { cache: "no-store", signal });
  return response.ok ? response.json() : null;
}

export function useDashboard(season: string, scope: Scope, view: View) {
  const [data, setData] = useState<SeasonData | null>(null);
  const [model, setModel] = useState<SeasonModel | null>(null);
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [test, setTest] = useState<Evaluation | null>(null);
  const [eda, setEda] = useState<Eda | null>(null);
  const [audit, setAudit] = useState<DrawAudit | null>(null);
  const [archive, setArchive] = useState<SeasonData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [analyticsError, setAnalyticsError] = useState("");
  const [analyticsLoading, setAnalyticsLoading] = useState(false);
  const [updated, setUpdated] = useState("");
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    let pending = false;
    setData(null);
    setLoading(true);
    const load = async () => {
      if (pending || controller.signal.aborted) return;
      pending = true;
      try {
        const response = await fetch(`/api/fixtures/match-centre?season=${season}&scope=${scope}`, {
          cache: "no-store", signal: controller.signal,
        });
        const body = await response.json();
        if (!response.ok) throw new Error(body.detail || "Не удалось загрузить матчи");
        if (!controller.signal.aborted) { setData(body); setError(""); setUpdated(new Date().toISOString()); }
      } catch (reason) {
        if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "Нет связи с сервером");
      } finally { pending = false; if (!controller.signal.aborted) setLoading(false); }
    };
    void load();
    const interval = setInterval(() => { if (!document.hidden) void load(); }, 30_000);
    const resume = () => { if (!document.hidden) void load(); };
    document.addEventListener("visibilitychange", resume);
    return () => { controller.abort(); clearInterval(interval); document.removeEventListener("visibilitychange", resume); };
  }, [season, scope, revision]);

  useEffect(() => {
    if (view === "fixtures") return;
    const controller = new AbortController();
    let pending = false;
    setAnalyticsLoading(true);
    setEvaluation(null);
    setEda(null);
    setArchive(null);
    const load = async () => {
      if (pending) return;
      pending = true;
      try {
        const signal = controller.signal;
        const [m, e, t, a, d, h] = await Promise.all([
          optional<SeasonModel>("/api/model", signal),
          optional<Evaluation>(`/api/analytics/evaluation?season=${season}`, signal),
          optional<Evaluation>("/api/analytics/evaluation?season=2025-26", signal),
          optional<Eda>(`/api/analytics/eda?season=${season}`, signal),
          optional<DrawAudit>("/api/analytics/draws", signal),
          optional<SeasonData>(`/api/fixtures/match-centre?season=${season}&scope=results`, signal),
        ]);
        if (!controller.signal.aborted) {
          setModel(m); setEvaluation(e); setTest(t); setEda(a); setAudit(d); setArchive(h);
          setAnalyticsError("");
        }
      } catch {
        if (!controller.signal.aborted) setAnalyticsError("Не удалось обновить аналитику. Попробуйте ещё раз.");
      } finally { pending = false; if (!controller.signal.aborted) setAnalyticsLoading(false); }
    };
    void load();
    const interval = setInterval(() => { if (!document.hidden) void load(); }, 300_000);
    return () => { controller.abort(); clearInterval(interval); };
  }, [season, view, revision]);

  return { data, model, evaluation, test, eda, audit, archive, loading, error, analyticsError,
    analyticsLoading, updated, refresh: () => setRevision(value => value + 1) };
}
