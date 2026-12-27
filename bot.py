import os, math, time, sqlite3, threading
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np, httpx
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes
from apscheduler.schedulers.background import BackgroundScheduler as AsyncIOScheduler

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
FD = os.environ["FOOTBALL_DATA_TOKEN"]
PORT = int(os.environ.get("PORT", "10000"))
MINP = float(os.environ.get("MIN_PROB", "0.55"))
MAXP = float(os.environ.get("MAX_PROB", "0.92"))
LIM = int(os.environ.get("DAILY_LIMIT", "15"))
DB = "bot.db"

def db():
    c = sqlite3.connect(DB)
    c.execute("CREATE TABLE IF NOT EXISTS matches(id INTEGER PRIMARY KEY, ext TEXT UNIQUE, league TEXT, hid TEXT, home TEXT, aid TEXT, away TEXT, kick TEXT, status TEXT, hg INT, ag INT)")
    c.execute("CREATE TABLE IF NOT EXISTS preds(mid INTEGER PRIMARY KEY, side TEXT, line REAL, prob REAL, s1 TEXT, s2 TEXT, s3 TEXT)")
    return c

def fd_get(path, params=None):
    time.sleep(1.1)
    r = httpx.get(f"https://api.football-data.org/v4{path}", headers={"X-Auth-Token": FD}, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def upsert(c, m):
    ext = str(m.get("id") or "")
    if not ext: return
    ft = (m.get("score") or {}).get("fullTime") or {}
    ko = m["utcDate"].replace("Z", "+00:00")[:19]
    c.execute("INSERT OR REPLACE INTO matches(ext,league,hid,home,aid,away,kick,status,hg,ag) VALUES(?,?,?,?,?,?,?,?,?,?)", (
        ext, (m.get("competition") or {}).get("name","?"),
        str((m.get("homeTeam") or {}).get("id","")), (m.get("homeTeam") or {}).get("name","?"),
        str((m.get("awayTeam") or {}).get("id","")), (m.get("awayTeam") or {}).get("name","?"),
        ko, m.get("status","SCHEDULED"), ft.get("home"), ft.get("away")
    ))

def wavg(v, d=0.85):
    if not v: return 1.35
    w = np.array([d ** (len(v)-1-i) for i in range(len(v))])
    return float(np.average(v, weights=w))

def lambdas(c, hid, aid):
    def f(tid):
        rows = c.execute("SELECT hid,hg,ag FROM matches WHERE status='FINISHED' AND hg IS NOT NULL AND (hid=? OR aid=?) ORDER BY kick DESC LIMIT 10", (tid, tid)).fetchall()
        return [(r[1],r[2]) if str(r[0])==tid else (r[2],r[1]) for r in rows[::-1]]
    hf, af = f(hid), f(aid)
    ha, hd = wavg([x[0] for x in hf]), wavg([x[1] for x in hf])
    aa, ad = wavg([x[0] for x in af]), wavg([x[1] for x in af])
    lh, la = (ha+ad)/2*1.15, (aa+hd)/2*0.90
    s = 1.35 / max(0.5, (lh+la)/2)
    return max(0.2, lh*s), max(0.2, la*s)

FACT = [math.factorial(i) for i in range(11)]

def matrix(lh, la):
    ph = [math.exp(-lh)*(lh**k)/FACT[k] for k in range(11)]
    pa = [math.exp(-la)*(la**k)/FACT[k] for k in range(11)]
    M = np.outer(ph, pa)
    rho = -0.10
    M[0,0] *= (1 - lh*la*rho); M[0,1] *= (1 + lh*rho)
    M[1,0] *= (1 + la*rho); M[1,1] *= (1 - rho)
    return M / M.sum()

def predict(M):
    d = np.zeros(21)
    for i in range(11):
        for j in range(11): d[i+j] += M[i,j]
    idx = np.arange(21)
    cands = []
    for line in (1.5,2.5,3.5,4.5):
        for side, p in (("ТБ", d[idx>line].sum()), ("ТМ", d[idx<line].sum())):
            if MINP <= p <= MAXP: cands.append((p, side, line))
    if not cands:
        for line in (1.5,2.5,3.5,4.5):
            for side, p in (("ТБ", d[idx>line].sum()), ("ТМ", d[idx<line].sum())):
                cands.append((p, side, line))
    p, side, line = max(cands)
    scores = sorted([(M[i,j], f"{i}:{j}") for i in range(11) for j in range(11)], reverse=True)[:3]
    return side, line, float(p), [x[1] for x in scores]

def pipeline():
    c = db()
    today = date.today()
    data = fd_get("/matches", {"dateFrom": (today-timedelta(days=60)).isoformat(), "dateTo": today.isoformat()})
    for m in data.get("matches", []): upsert(c, m)
    c.commit()
    rows = c.execute("SELECT id,hid,aid FROM matches WHERE status IN ('SCHEDULED','TIMED')").fetchall()
    for mid, hid, aid in rows:
        lh, la = lambdas(c, hid, aid)
        side, line, prob, sc = predict(matrix(lh, la))
        c.execute("INSERT OR REPLACE INTO preds VALUES(?,?,?,?,?,?,?)", (mid, side, line, prob, sc[0], sc[1], sc[2]))
    c.commit(); c.close()
    print("pipeline ok", flush=True)

async def start(u: Update, c: ContextTypes.DEFAULT_TYPE):
    await u.message.reply_text("⚽ Бот аналитики\n/today — прогнозы\n/match Команда1 vs Команда2")

async def today(u: Update, c: ContextTypes.DEFAULT_TYPE):
    con = db()
    rows = con.execute("SELECT p.side,p.line,p.prob,p.s1,p.s2,p.s3,m.home,m.away,m.league FROM preds p JOIN matches m ON m.id=p.mid WHERE m.status IN ('SCHEDULED','TIMED') ORDER BY p.prob DESC LIMIT ?", (LIM,)).fetchall()
    con.close()
    if not rows:
        await u.message.reply_text("Прогнозов нет. Подождите минуту.")
        return
    for side,line,prob,s1,s2,s3,h,a,lg in rows:
        await u.message.reply_text(f"⚽ {h} — {a}\n🏆 {lg}\n🎯 Тотал: {side} {line} ({prob:.0%})\n📊 Счёт: {s1} | {s2} | {s3}")

async def match(u: Update, c: ContextTypes.DEFAULT_TYPE):
    t = " ".join(c.args)
    if " vs " not in t.lower():
        await u.message.reply_text("Формат: /match Команда1 vs Команда2"); return
    i = t.lower().index(" vs ")
    h, a = t[:i], t[i+4:]
    con = db()
    rows = con.execute("SELECT p.side,p.line,p.prob,p.s1,p.s2,p.s3,m.home,m.away FROM preds p JOIN matches m ON m.id=p.mid WHERE m.home LIKE ? AND m.away LIKE ?", (f"%{h}%", f"%{a}%")).fetchall()
    con.close()
    if not rows:
        await u.message.reply_text("Не найдено."); return
    for side,line,prob,s1,s2,s3,hh,aa in rows:
        await u.message.reply_text(f"⚽ {hh} — {aa}\n🎯 {side} {line} ({prob:.0%})\n📊 Счёт: {s1} | {s2} | {s3}")

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass

threading.Thread(target=lambda: HTTPServer(("0.0.0.0", PORT), H).serve_forever(), daemon=True).start()
threading.Thread(target=pipeline, daemon=True).start()
app = Application.builder().token(TOKEN).build()
app.add_handler(CommandHandler("start", start))
app.add_handler(CommandHandler("today", today))
app.add_handler(CommandHandler("match", match))
s = AsyncIOScheduler(timezone="Europe/Berlin")
s.add_job(pipeline, "cron", hour=8)
s.add_job(pipeline, "cron", hour=14)
s.add_job(pipeline, "cron", hour=18, minute=30)
s.start()
app.run_polling()
