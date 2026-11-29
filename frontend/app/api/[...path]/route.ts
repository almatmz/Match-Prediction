import { NextRequest, NextResponse } from "next/server";

export async function GET(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  const endpoint = path.join("/");
  if (!["fixtures/upcoming", "fixtures/season", "fixtures/match-centre", "analytics/evaluation", "analytics/eda", "analytics/draws", "analytics/predictions.csv", "metrics/backtest", "model", "health/ready"].includes(endpoint) && !/^predictions\/\d+$/.test(endpoint)) {
    return NextResponse.json({ detail: "Unknown endpoint" }, { status: 404 });
  }
  const origin = process.env.API_INTERNAL_URL || "http://127.0.0.1:8000";
  try {
    const response = await fetch(`${origin}/${endpoint}${request.nextUrl.search}`, { cache: "no-store", signal: AbortSignal.timeout(15000) });
    if (endpoint.endsWith(".csv")) return new NextResponse(await response.text(), { status: response.status, headers: { "Content-Type": "text/csv;charset=utf-8", "Content-Disposition": `attachment; filename="pitchpulse.csv"` } });
    const data = await response.json();
    return NextResponse.json(data, { status: response.status });
  } catch {
    return NextResponse.json({ detail: "Backend API недоступен. Проверьте сервис api и API_INTERNAL_URL." }, { status: 502 });
  }
}
